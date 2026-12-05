from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor


def bangun():
    """Satu GradientBoostingRegressor per target (sesuai notebook, random_state=42)."""
    return MultiOutputRegressor(GradientBoostingRegressor(random_state=42))
