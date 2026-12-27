"""PuLP için CBC çözücüsünü seçer."""

from __future__ import annotations

import platform
import shutil

import pulp


def cbc_cozucu(msg: bool = False) -> pulp.LpSolver:
    """Apple işlemcili Mac’lerde varsa sistemdeki CBC’yi, diğer durumlarda PuLP ile gelen CBC’yi kullanır."""
    apple_islemci = platform.system() == "Darwin" and platform.machine() == "arm64"
    sistemdeki = shutil.which("cbc") if apple_islemci else None
    if sistemdeki:
        return pulp.COIN_CMD(path=sistemdeki, msg=msg)
    return pulp.PULP_CBC_CMD(msg=msg)
