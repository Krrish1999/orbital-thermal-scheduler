"""Simulation parameters for the 8 kW LEO orbital AI node."""

# Physics constants
SIGMA = 5.670374419e-8          # Stefan-Boltzmann constant (W / m^2 K^4)
T_SPACE_K = 3.0                 # Deep-space background temperature (K)

# 500 km LEO orbit: ~94 min period, ~35 min eclipse
ORBIT_PERIOD_S = 94 * 60
ECLIPSE_DURATION_S = 35 * 60
NUM_ORBITS = 3
DT_S = 10
TOTAL_TIME_S = ORBIT_PERIOD_S * NUM_ORBITS

# Shared bus and power hardware
MAX_COMPUTE_W = 8000.0
SOLAR_GEN_W = 10500.0
BATTERY_CAP_WH = 3500.0         # ~20 kg class pack
INIT_SOC_FRAC = 0.90
MIN_SOC_PCT = 20.0              # Hard safe battery floor

# Total radiator and thermal properties (split evenly across tiles)
RADIATOR_AREA_M2 = 16.0
EMISSIVITY = 0.85
THERMAL_MASS_J_K = 135000.0
EXT_HEAT_SUN_W_M2 = 350.0       # Stray solar + Earth albedo/IR
EXT_HEAT_ECLIPSE_W_M2 = 150.0   # Earth IR only
SHUTTER_CLOSED_FACTOR = 0.35    # Effective area & flux multiplier when closed

# 2x4 modular tile panel
TILE_ROWS = 2
TILE_COLS = 4
NUM_TILES = TILE_ROWS * TILE_COLS
TILE_MAX_COMPUTE_W = MAX_COMPUTE_W / NUM_TILES
TILE_RADIATOR_AREA_M2 = RADIATOR_AREA_M2 / NUM_TILES
TILE_THERMAL_MASS_J_K = THERMAL_MASS_J_K / NUM_TILES
TILE_COUPLING_W_K = 10.0        # Orthogonal panel conduction between neighbors

# Temperature bounds (Celsius)
TEMP_MAX_C = 85.0
TEMP_MIN_C = -20.0
TEMP_INIT_C = 45.0

# Smart v2 control tuning
V2_ECLIPSE_FLOOR_SOC_PCT = 30.0
V2_TARGET_TEMP_C = 83.5
V2_KP_W_PER_C = 1200.0
V2_SHUTTER_CLOSE_BELOW_C = 15.0
V2_CHECKPOINT_WINDOW_S = 0      # 0 assumes async checkpointing; try 300 for 5-min ramp-down
V2_FRONTLOAD_BASE = 0.35        # Set base=1.0, slope=0.0 for constant eclipse power
V2_FRONTLOAD_SLOPE = 1.30

# Smart v3 per-tile control tuning
V3_ECLIPSE_FLOOR_SOC_PCT = 30.0
V3_TARGET_TEMP_C = 83.5
V3_MAX_STEP_TEMP_C = 84.5       # One-step discrete ceiling guard below 85°C
V3_KP_TILE_W_PER_C = 150.0      # Equivalent to 1200 W/°C across 8 tiles
V3_SHUTTER_CLOSE_BELOW_C = 15.0
V3_COLD_BOOST_BELOW_C = 10.0
V3_COLD_BOOST_W = 2200.0
V3_SURVIVAL_LOAD_W = 400.0
V3_FRONTLOAD_BASE = 0.35
V3_FRONTLOAD_SLOPE = 1.30

# Radiation faults and effective goodput accounting
FAULT_SEED = 42
NUM_SEU_EVENTS = 3
SEU_DURATION_S = 120
THROTTLE_PENALTY_FRAC = 0.35    # Efficiency loss while tile temp > 85°C
PERIODIC_CHECKPOINT_S = 600     # 10-min interval for Baseline / v1 / v2
