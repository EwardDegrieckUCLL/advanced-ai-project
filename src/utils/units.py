def mgs_to_mgkgh(mgs, weight):
    """Convert drug rate in mg/s to mg/kg/h"""
    mgh = mgs * 3600
    return mgh / weight


def mcgs_to_gamma(mcgs, weight):
    """Convert drug rate in mcg/s to gamma (mcg/kg/min"""
    mcgmin = mcgs * 60
    return mcgmin / weight
