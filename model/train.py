from sklearn.ensemble import StackingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score


def train_model(
    X_train,
    y_train,
    X_test,
    y_test,
    knn_neighbors,
    tree_depth,
    rf_estimators
):
    base_learners = [
        ("lr", LinearRegression()),
        ("dt", DecisionTreeRegressor(max_depth=tree_depth)),
        ("knn", KNeighborsRegressor(n_neighbors=knn_neighbors))
    ]

    meta_learner = RandomForestRegressor(
        n_estimators=rf_estimators
    )

    model = StackingRegressor(
        estimators=base_learners,
        final_estimator=meta_learner
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return model, y_pred, mse, r2