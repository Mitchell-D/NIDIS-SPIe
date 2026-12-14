import numpy as np
import pickle as pkl
import scipy.stats as spstats
import pandas as pd
from datetime import datetime,timedelta
from pathlib import Path
import matplotlib.pyplot as plt

from plotting import plot_timeseries

if __name__=="__main__":


    x_range = np.linspace(0, 199, 200)
    dists = [
        "gamma", "gumbel_r", "fisk", "lognorm",
        "logistic", "norm", "weibull_min",
        ]
    windows = [15, 30, 45, 60]
    plot_doy_ix = 120
    plot_dist = "fisk"
    plot_window = 15
    cmap_name = "RdYlBu"

    pkl_path = Path("data/nonstationarity/nonst_USC00018446.pkl")
    nsp = pkl.load(pkl_path.open("rb"))

    fig_spec = {
        "figsize":(16,14),
        "share_x":True,
        "title":"",
        "constrained_layout":False
        }

    x_spec = {
        "label":"Cumulative Precip",
        "formatter":None,
        "rotation":0,
        }
    pane_spec = [
        {
            "title":"Precipitation",
            "height_ratio":1,
            "y_groups":[
                {
                    "label":"Precip",
                    "color":"black",
                    "tick_position":"left",
                    "limits":[0,1],
                    "series":[],
                    },
                ],
            },
        {
            "title":"Effective Precipitation",
            "height_ratio":1,
            "y_groups":[
                {
                    "label":"Effective Precip",
                    "color":"black",
                    "tick_position":"left",
                    "limits":[0,1],
                    "series":[],
                    },
                ],
            }
        ]

    cmap = plt.get_cmap(cmap_name)
    colors = cmap(np.linspace(0, 1, len(nsp)))
    plot_data = {
        "x":x_range,
        }
    for i,r in enumerate(nsp):
        wdw_ix = r["window_sizes"].index(plot_window)
        dist_ix = r["distributions"].index(plot_dist)
        y0 = r["start_date"].year
        yf = r["end_date"].year
        #wdw_ix = windows.index(plot_window)
        #dist_ix = dists.index(plot_dist)

        pspi = r["spi"]["params"][dist_ix, wdw_ix, plot_doy_ix].tolist()
        dspi = getattr(spstats, plot_dist)(*pspi)
        kspi = f"spi_{y0}_{yf}"
        plot_data[kspi] = dspi.cdf(x_range)
        pane_spec[0]["y_groups"][0]["series"].append({
            "key":kspi,
            "label":kspi,
            "color":colors[i],
            "linestyle":"-",
            "linewidth":1.8,
            })

        pspie = r["spie"]["params"][dist_ix, wdw_ix, plot_doy_ix].tolist()
        dspie = getattr(spstats, plot_dist)(*pspie)
        kspie = f"spie_{y0}_{yf}"
        plot_data[kspie] = dspie.cdf(x_range)
        pane_spec[1]["y_groups"][0]["series"].append({
            "key":kspie,
            "label":kspie,
            "color":colors[i],
            "linestyle":"-",
            "linewidth":1.8,
            })

    df = pd.DataFrame(plot_data)
    df.set_index("x")

    plot_timeseries(
        data=df,
        plot_spec={
            "figure":fig_spec,
            "x":x_spec,
            "panes":pane_spec,
            },
        show=True,
        )
