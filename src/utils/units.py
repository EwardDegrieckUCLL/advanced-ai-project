def mgs_to_mgkgh(mgs, weight):
    """Convert drug rate in mg/s to mg/kg/h"""
    mgh = mgs * 3600
    return mgh / weight


def mgkgh_to_mgs(mgkgh, weight):
    """Convert drug rate in mg/kg/h to mg/s"""
    mgkgs = mgkgh / 3600
    return mgkgs * weight


def mcgs_to_gamma(mcgs, weight):
    """Convert drug rate in mcg/s to gamma (mcg/kg/min)"""
    mcgmin = mcgs * 60
    return mcgmin / weight


def gamma_to_mcgs(gamma, weight):
    """Convert drug rate in gamma (mcg/kg/min) to mcg/s"""
    mckgs = gamma / 60
    return mckgs * weight


def time_to_steps(time, t_s):
    return int(time / t_s)


def steps_to_time(steps, t_s):
    return int(steps * t_s)


def format_event_time(seconds: int) -> str:
    minutes, rem_seconds = divmod(max(0, int(seconds)), 60)
    return f"{minutes}min{rem_seconds:02d}"
