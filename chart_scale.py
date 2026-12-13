"""Scale of the AD 2-16 parking chart: converts chart pixels to metres along and across runway 14/32."""
import numpy as np

# (pixel x on the chart, distance from threshold 14 in metres)
X_ANCHORS = np.array([(313, 0), (450, 332.5), (492, 404.9), (572.5, 545.5), (642.5, 671.2), (832.5, 1024.4),
                      (916, 1277.4), (939, 1339.8), (1119, 1850.6), (1187, 2059.6), (1293, 2358.3),
                      (1357, 2539.6), (1558, 3207.0)])
RUNWAY_Y_PX = 690          # pixel row of the runway centreline
METRES_PER_PX_Y = 2.85        # uniform scale across the runway


def px_to_along(x):
    return float(np.interp(x, X_ANCHORS[:, 0], X_ANCHORS[:, 1]))


def px_to_offset(y):
    return -(RUNWAY_Y_PX - y) * METRES_PER_PX_Y
