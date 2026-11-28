import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap

STYLE, OUT = sys.argv[1], sys.argv[2]
plt.style.use(STYLE)

LON0, LON1, LAT0, LAT1 = -69.3, -66.5, 9.70, 11.15

EVENTS = {  # name: (lat, lon, marker, filled, label)
    "fs": (10.3713, -68.5564, "o", True, "M 7.2 Foreshock"),
    "ms": (10.5955, -67.2205, "D", True, "M 7.5 Mainshock"),
    "ms0": (10.4351, -68.4716, "^", False, "M 7.5 Early Location"),
}
CITIES = {  # approximate positions, used only as label anchors
    "Caracas": (10.49, -66.88),
    "Catia La Mar": (10.60, -67.03),
    "Puerto Cabello": (10.47, -68.01),
    "Morón": (10.49, -68.20),
    "Tucacas": (10.79, -68.32),
    "San Felipe": (10.34, -68.74),
    "Valencia": (10.16, -68.00),
    "Maracay": (10.25, -67.60),
}

import math

C_OR, C_NV, C_BL = "#EB5E24", "#283747", "#1C8DBB"   # volta.mplstyle cycle

fig, ax = plt.subplots(figsize=(6.5, 4.0))
m = Basemap(projection="cyl", llcrnrlon=LON0, urcrnrlon=LON1,
            llcrnrlat=LAT0, urcrnrlat=LAT1, resolution="h", ax=ax)
m.drawmapboundary(fill_color="white", linewidth=0.8, zorder=0)
m.fillcontinents(color="#E6E6E6", lake_color="white", zorder=1)
m.drawcoastlines(linewidth=0.6, color="black", zorder=2)
m.drawparallels([9.75, 10.0, 10.25, 10.5, 10.75, 11.0], labels=[1, 0, 0, 0],
                linewidth=0.4, color="0.55", dashes=[1, 2], fontsize=9,
                fmt=lambda v: f"{v:.2f}\u00b0N")
m.drawmeridians([-69.0, -68.5, -68.0, -67.5, -67.0], labels=[0, 0, 0, 1],
                linewidth=0.4, color="0.55", dashes=[1, 2], fontsize=9,
                fmt=lambda v: f"{abs(v - 360 if v > 180 else v):.1f}\u00b0W")
ax.grid(False)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.xaxis.labelpad = 14
ax.yaxis.labelpad = 40

# label offsets (dlon, dlat, ha, va) chosen to avoid coast, lake and markers
OFF = {
    "Caracas": (0.0, -0.045, "center", "top"),
    "Catia La Mar": (0.0, 0.05, "center", "bottom"),
    "Puerto Cabello": (0.0, -0.045, "center", "top"),
    "Morón": (-0.03, 0.04, "right", "bottom"),
    "Tucacas": (-0.03, 0.0, "right", "center"),
    "San Felipe": (-0.03, 0.0, "right", "center"),
    "Valencia": (-0.03, 0.0, "right", "center"),
    "Maracay": (0.03, 0.0, "left", "center"),
}
for name, (lat, lon) in CITIES.items():
    x, y = m(lon, lat)
    dx, dy, ha, va = OFF[name]
    ax.plot(x, y, "s", ms=3.5, color="black", zorder=5)
    ax.text(x + dx, y + dy, name, fontsize=8, ha=ha, va=va, zorder=6)

colors = {"fs": C_BL, "ms": C_OR, "ms0": C_OR}
for key, (lat, lon, mk, filled, lab) in EVENTS.items():
    x, y = m(lon, lat)
    ax.plot(x, y, mk, ms=8, mec="black", mew=0.8,
            mfc=colors[key] if filled else "white", label=lab, zorder=7)

# 50 km scale bar, lower left (empty area)
LATSB, LONSB = 9.84, -69.15
dlon = 50.0 / (111.32 * math.cos(math.radians(LATSB)))
for i, c in enumerate(("black", "white")):
    ax.add_patch(plt.Rectangle((LONSB + i * dlon / 2, LATSB), dlon / 2, 0.02,
                               fc=c, ec="black", lw=0.7, zorder=8))
for xx, t in ((LONSB, "0"), (LONSB + dlon / 2, "25"), (LONSB + dlon, "50 km")):
    ax.text(xx, LATSB + 0.035, t, ha="center", va="bottom", fontsize=8, zorder=8)

ax.annotate("N", xy=(-66.62, 11.10), xytext=(-66.62, 10.95), ha="center",
            va="center", fontsize=10, arrowprops=dict(arrowstyle="-|>",
            color="black", lw=1.0))
ax.text(-67.75, 10.98, "Caribbean Sea", fontsize=9, style="italic",
        color="0.35", ha="center", zorder=3)
ax.set_title("Study Region and the 24 June 2026 Earthquake Doublet")
ax.legend(loc="lower right", fontsize=8, framealpha=1.0, edgecolor="black",
          fancybox=False)
fig.savefig(OUT)
print("saved", OUT)
