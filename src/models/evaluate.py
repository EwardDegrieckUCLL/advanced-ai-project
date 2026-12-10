from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def evaluate(y_true, y_pred, is_change, is_switch_off):
    """MAE and RMSE: all dosing rows, all changes, changes without switch-off."""
    no_off = is_change & ~is_switch_off
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAE change": mean_absolute_error(y_true[is_change], y_pred[is_change]),
        "RMSE change": root_mean_squared_error(y_true[is_change], y_pred[is_change]),
        "MAE change no off": mean_absolute_error(y_true[no_off], y_pred[no_off]),
        "RMSE change no off": root_mean_squared_error(y_true[no_off], y_pred[no_off]),
    }
