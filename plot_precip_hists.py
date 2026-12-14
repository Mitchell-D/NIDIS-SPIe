import zarr
import numpy as np
import json
import pickle as pkl
from pathlib import Path
from datetime import datetime
from multiprocessing import Pool
import scipy.stats as spstats

from plotting import plot_lines
from calc_spi_dists import get_ghcnd_precip

if __name__=="__main__":
    zarr_store = Path("data/zarr/ghcnd.zarr")
    get_station = "USC00017366"
    hist_bins = 128
    hist_bounds = (0, 50)
    #get_station = "GA_Newton_8_W"
    #get_station = "GA_Newton_11_SW"

    """ ------------( end normal configuration )------------ """

    #zs = zarr.open(zarr_store, mode="r", path=f"/stations/{get_station}")

    dates,precip,eprecip = get_ghcnd_precip(zarr_store, get_station)
    print(len(dates))
    print(precip.shape, eprecip.shape)

    phy,phx = np.histogram(
        precip, bins=hist_bins, range=hist_bounds, density=True
        )
    ehy,_ = np.histogram(
        eprecip, bins=hist_bins, range=hist_bounds, density=True
        )

    phx = (phx[:-1] + phx[1:]) / 2

    y0 = dates[0].strftime("%Y")
    yf = dates[-1].strftime("%Y")

    plot_lines(
        domain=phx[1:],
        ylines=[phy[1:], ehy[1:]],
        #fig_path=fig_dir.joinpath(
        #    f"spi-err-timeline_{ek}_w{wk}_{sid}.png"
        #    ),
        labels=["Precipitation", "Effective Precipitation"],
        show=True,
        plot_spec={
            "title":f"Precipitation Histogram ({get_station}; {y0} - {yf})",
            "xlabel":"Precipitation Ammount (mm)",
            "ylabel":"Frequency",
            #"yscale":"log" if ek=="ad" else "linear",
            #"cmap":"rainbow",
            },
        )
