"""Vehicle parameters shared by the ground-truth generator and the physics model."""
from dataclasses import dataclass

from vehiclemodels.parameters_vehicle2 import parameters_vehicle2

DT = 0.01  # sample time of the dataset [s] (100 Hz)

# Indices into the 29-dim CommonRoad multi-body state (vehiclemodels 3.0.2).
MB_DELTA, MB_VX, MB_YAW_RATE, MB_VY = 2, 3, 5, 10
MB_WHEEL_SPEEDS = slice(23, 27)  # LF, RF, LR, RR angular speeds [rad/s]


@dataclass(frozen=True)
class BicycleGeometry:
    m: float    # total mass [kg]
    I_z: float  # yaw inertia [kg m^2]
    l_f: float  # CoG to front axle [m]
    l_r: float  # CoG to rear axle [m]

    @property
    def wheelbase(self) -> float:
        return self.l_f + self.l_r


def mb_params():
    """CommonRoad parameter set for vehicle 2 (BMW 320i)."""
    return parameters_vehicle2()


def bicycle_geometry(p=None) -> BicycleGeometry:
    p = mb_params() if p is None else p
    return BicycleGeometry(m=float(p.m), I_z=float(p.I_z), l_f=float(p.a), l_r=float(p.b))
