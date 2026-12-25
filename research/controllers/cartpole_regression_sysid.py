"""Episode-aware regression shared with the linear-system experiments."""

if __package__:
    from .regression_sysid import RegressionSystemID
else:
    from regression_sysid import RegressionSystemID

__all__ = ["RegressionSystemID"]
