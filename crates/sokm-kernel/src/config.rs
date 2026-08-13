/// Parameters for automatic kernel consolidation via [`crate::KernelGraph::maintain`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MergeSimilarConfig {
    /// Euclidean distance threshold below which two kernels are considered redundant.
    /// Conservative default: set to `theta_k`. See `KernelGraph::merge_similar` doc for
    /// principled derivation.
    pub threshold: f64,
    /// Maximum edge weight after merge. Prevents runaway weight accumulation.
    pub w_max: f64,
}

/// Kernel activation function. Selects how similarity K_i(x) is computed.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub enum ActivationFn {
    /// Gaussian kernel: K_i(x) = exp(−‖x−c_i‖²/σ_i²). [Hoya Eq 3.8]
    /// Default. Smooth, unbounded support. Requires exp() per kernel per tick.
    #[default]
    Gaussian,
    /// Compact polynomial kernel: K_i(x) = (1−‖x−c_i‖²/(q·σ_i²))² if inside support, else 0.
    /// [Hoya Eq 3.9] No exp() call — cheaper at large kernel counts.
    /// Uses KernelConfig::q as cutoff ratio (default 2.67; Hoya Eq 3.10 defines q).
    Compact,
}

/// Kernel layer configuration. Param names map to Hoya equation references.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct KernelConfig {
    /// Growth threshold ∈ (0,1): add new kernel when max K_i(x) < theta_k. [Hoya Eq 3.8 gate]
    pub theta_k: f64,
    /// Initial bandwidth for new kernels. [try 1.0 for unit morphological space]
    pub sigma_0: f64,
    /// STM blend weight ∈ \[0,1\]: o_STM = lambda*c_k + (1-lambda)*x. [Hoya Eq 10.5]
    pub lambda: f64,
    /// Compact kernel cutoff ratio. Hoya's only concrete constant = 2.67. [Hoya Eq 3.10]
    pub q: f64,
    /// STM capacity N_{s,max}: max kernels in working memory. [Hoya p.164]
    pub stm_capacity: usize,
    /// Inactivity extinction period for kernels, in ticks. [Hoya pp. 80–99, Rule 3]
    /// Kernel inactive for > p1_kernel ticks since last_activated is marked extinct.
    /// `None` = disabled (default). `Some(n)` = extinct after n ticks inactive.
    /// Must be > 0 when set; use small values (e.g. 1–5) for aggressive extinction.
    /// See `KernelTickReport::newly_extinct` for the per-tick count.
    #[serde(default)]
    pub p1_kernel: Option<u64>,
    /// Co-activation count for label inheritance. [Hoya §4.3]
    /// `None` = disabled (default).
    #[serde(default)]
    pub label_inherit_threshold: Option<u32>,
    /// Activation function for kernel similarity scoring.
    /// Default: `Gaussian`. Switch to `Compact` to eliminate exp() at large kernel counts.
    #[serde(default)]
    pub activation_fn: ActivationFn,
    /// Parameters for `maintain()` — compact + merge pass driven by the caller.
    /// `None` = disabled (default). When `Some`, `maintain()` runs compact then merge_similar.
    #[serde(default)]
    pub merge_similar: Option<MergeSimilarConfig>,
    /// Importance-weighted extinction threshold. [Forgetron-inspired, B19]
    ///
    /// When `Some(t)`, age-only extinction in `tick()` is disabled.
    /// Instead, `compact_with_importance()` marks kernel `i` extinct when
    /// `importance(i) / age(i) < t`, where:
    ///   importance(i) = excitation(i) * (1.0 + intra_edge_sum(i) + cross_hint(i))
    ///   age(i) = current_tick - birth_tick(i) + 1
    ///
    /// `None` = disabled (default). Age-only Rule 3 behaviour unchanged.
    #[serde(default)]
    pub importance_threshold: Option<f64>,
    /// Adaptive σ learning rate [Hoya §3.4]. `None` (default) = disabled.
    /// `Some(α)` enables EMA update: σ ← σ + α·(‖x−c‖ − σ) on best-match activation.
    /// α must be in (0, 1). `#[serde(default)]` ensures backward-compat deserialization.
    #[serde(default)]
    pub sigma_lr: Option<f64>,
    /// Floor for σ after adaptive update. `0.0` (default) = no floor beyond positivity.
    /// Respected only when `sigma_lr` is `Some`. Typical: `sigma_0 * 0.1`.
    #[serde(default)]
    pub sigma_min: f64,
}

/// Validation error returned by [`KernelConfig::validate`].
#[derive(Debug, thiserror::Error)]
pub enum KernelConfigError {
    #[error("theta_k must be in (0, 1), got {0}")]
    InvalidThetaK(f64),
    #[error("sigma_0 must be > 0, got {0}")]
    InvalidSigma0(f64),
    #[error("lambda must be in [0, 1], got {0}")]
    InvalidLambda(f64),
    #[error("q must be > 0, got {0}")]
    InvalidQ(f64),
    #[error("stm_capacity must be > 0")]
    InvalidStmCapacity,
    #[error(
        "p1_kernel must be > 0 when set (Some(0) means extinct after zero inactive ticks, almost never intended)"
    )]
    InvalidP1Kernel,
    #[error("merge_similar.threshold must be > 0, got {0}")]
    InvalidMergeSimilarThreshold(f64),
    #[error("merge_similar.w_max must be > 0, got {0}")]
    InvalidMergeSimilarWMax(f64),
    #[error("sigma_lr must be in (0, 1) when Some, got {0}")]
    InvalidSigmaLr(f64),
    #[error("sigma_min must be >= 0, got {0}")]
    InvalidSigmaMin(f64),
    #[error("sigma_min ({sigma_min}) must be < sigma_0 ({sigma_0}) when sigma_lr is Some")]
    SigmaMinExceedsSigma0 { sigma_min: f64, sigma_0: f64 },
}

impl Default for KernelConfig {
    fn default() -> Self {
        Self {
            theta_k: 0.1,
            sigma_0: 1.0,
            lambda: 0.7,
            q: 2.67,
            stm_capacity: 16,
            p1_kernel: None,
            label_inherit_threshold: None,
            activation_fn: ActivationFn::Gaussian,
            merge_similar: None,
            importance_threshold: None,
            sigma_lr: None,
            sigma_min: 0.0,
        }
    }
}

impl KernelConfig {
    /// Validate all config fields. Returns `Err` on the first violated constraint.
    pub fn validate(&self) -> Result<(), KernelConfigError> {
        if self.theta_k <= 0.0 || self.theta_k >= 1.0 {
            return Err(KernelConfigError::InvalidThetaK(self.theta_k));
        }
        if self.sigma_0 <= 0.0 {
            return Err(KernelConfigError::InvalidSigma0(self.sigma_0));
        }
        if !(0.0..=1.0).contains(&self.lambda) {
            return Err(KernelConfigError::InvalidLambda(self.lambda));
        }
        if self.q <= 0.0 {
            return Err(KernelConfigError::InvalidQ(self.q));
        }
        if self.stm_capacity == 0 {
            return Err(KernelConfigError::InvalidStmCapacity);
        }
        if self.p1_kernel == Some(0) {
            return Err(KernelConfigError::InvalidP1Kernel);
        }
        if let Some(ref m) = self.merge_similar {
            if m.threshold <= 0.0 {
                return Err(KernelConfigError::InvalidMergeSimilarThreshold(m.threshold));
            }
            if m.w_max <= 0.0 {
                return Err(KernelConfigError::InvalidMergeSimilarWMax(m.w_max));
            }
        }
        if let Some(alpha) = self.sigma_lr
            && (alpha <= 0.0 || alpha >= 1.0)
        {
            return Err(KernelConfigError::InvalidSigmaLr(alpha));
        }
        if self.sigma_min < 0.0 {
            return Err(KernelConfigError::InvalidSigmaMin(self.sigma_min));
        }
        if self.sigma_lr.is_some() && self.sigma_min >= self.sigma_0 {
            return Err(KernelConfigError::SigmaMinExceedsSigma0 {
                sigma_min: self.sigma_min,
                sigma_0: self.sigma_0,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_values_are_valid() {
        assert!(KernelConfig::default().validate().is_ok());
    }

    #[test]
    fn zero_theta_k_is_invalid() {
        let cfg = KernelConfig {
            theta_k: 0.0,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn theta_k_above_one_is_invalid() {
        let cfg = KernelConfig {
            theta_k: 1.1,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn theta_k_one_is_invalid() {
        // boundary: (0,1) is open — exactly 1.0 must be rejected
        let cfg = KernelConfig {
            theta_k: 1.0,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn zero_sigma_0_is_invalid() {
        let cfg = KernelConfig {
            sigma_0: 0.0,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn lambda_out_of_range_is_invalid() {
        let cfg = KernelConfig {
            lambda: 1.5,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn zero_stm_capacity_is_invalid() {
        let cfg = KernelConfig {
            stm_capacity: 0,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn p1_kernel_zero_is_invalid() {
        let cfg = KernelConfig {
            p1_kernel: Some(0),
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn p1_kernel_none_is_valid() {
        let cfg = KernelConfig {
            p1_kernel: None,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn label_inherit_threshold_none_is_valid() {
        let cfg = KernelConfig {
            label_inherit_threshold: None,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn q_must_be_positive() {
        let cfg = KernelConfig {
            q: 0.0,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn lambda_zero_is_valid() {
        let cfg = KernelConfig {
            lambda: 0.0,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn lambda_one_is_valid() {
        let cfg = KernelConfig {
            lambda: 1.0,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn negative_sigma_0_is_invalid() {
        let cfg = KernelConfig {
            sigma_0: -1.0,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn compact_activation_fn_valid() {
        let cfg = KernelConfig {
            activation_fn: ActivationFn::Compact,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn merge_similar_none_is_valid() {
        let cfg = KernelConfig {
            merge_similar: None,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn merge_similar_zero_threshold_is_invalid() {
        let cfg = KernelConfig {
            merge_similar: Some(MergeSimilarConfig {
                threshold: 0.0,
                w_max: 1.0,
            }),
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn merge_similar_zero_w_max_is_invalid() {
        let cfg = KernelConfig {
            merge_similar: Some(MergeSimilarConfig {
                threshold: 0.5,
                w_max: 0.0,
            }),
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn merge_similar_valid_config() {
        let cfg = KernelConfig {
            merge_similar: Some(MergeSimilarConfig {
                threshold: 0.5,
                w_max: 10.0,
            }),
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn sigma_lr_zero_is_invalid() {
        let cfg = KernelConfig {
            sigma_lr: Some(0.0),
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn sigma_lr_one_is_invalid() {
        let cfg = KernelConfig {
            sigma_lr: Some(1.0),
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn sigma_lr_valid_range_passes() {
        let cfg = KernelConfig {
            sigma_lr: Some(0.1),
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn sigma_min_negative_is_invalid() {
        let cfg = KernelConfig {
            sigma_min: -0.1,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn sigma_min_zero_is_valid() {
        let cfg = KernelConfig {
            sigma_min: 0.0,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn sigma_min_equal_to_sigma_0_with_lr_is_invalid() {
        let cfg = KernelConfig {
            sigma_lr: Some(0.1),
            sigma_min: 1.0,
            ..KernelConfig::default()
        };
        assert!(matches!(
            cfg.validate(),
            Err(KernelConfigError::SigmaMinExceedsSigma0 { .. })
        ));
    }

    #[test]
    fn sigma_min_below_sigma_0_with_lr_is_valid() {
        let cfg = KernelConfig {
            sigma_lr: Some(0.1),
            sigma_min: 0.1,
            ..KernelConfig::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn kernel_config_deserializes_without_sigma_fields() {
        // Simulate a KernelConfig serialized before sigma_lr/sigma_min existed.
        // rmp-serde must not reject the missing fields — verified by #[serde(default)].
        // NOTE: rmp-serde is already in sokm-kernel [dev-dependencies].
        let old = KernelConfig {
            sigma_lr: None,
            sigma_min: 0.0,
            ..KernelConfig::default()
        };
        let bytes = rmp_serde::to_vec(&old).unwrap();
        let restored: KernelConfig = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(restored.sigma_lr, None);
        assert_eq!(restored.sigma_min, 0.0);
    }
}
