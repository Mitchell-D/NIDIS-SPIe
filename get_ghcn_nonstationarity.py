import numpy as np
import pickle as pkl
import zarr
from datetime import datetime,timedelta
from pathlib import Path

from helpers import effect,doy_window_slices,fit_and_check_dists

def calc_spi_dists(
        dates, precip, eff_precip, window_sizes, distributions,
        hist_bins, hist_bounds_spi, hist_bounds_spie, nan_threshold=.2,
        ):
    """ """
    samples_spie = np.full((len(window_sizes), 366, 2), 0, dtype=np.uint32)
    params_spie = np.empty((len(distributions), len(window_sizes), 366, 3))
    err_spie = np.empty((len(distributions), len(window_sizes), 366, 3))
    samples_spi = np.full((len(window_sizes), 366, 2), 0, dtype=np.uint32)
    params_spi = np.empty((len(distributions), len(window_sizes), 366, 3))
    err_spi = np.empty((len(distributions), len(window_sizes), 366, 3))
    for wix,wsize in enumerate(window_sizes):
        for dix,slcs in enumerate(doy_window_slices(dates, wsize)):
            pagg = []
            for s in slcs:
                xp = precip[s]
                if np.count_nonzero(np.isnan(xp))/xp.size > nan_threshold:
                    continue

                samples_spi[wix,dix,0] += 1

                xpsum = np.nansum(xp)
                if xpsum <= 0:
                    samples_spi[wix,dix,1] += 1
                else:
                    pagg.append(xpsum)

            pagg = np.array(pagg)

            tmp_params_spi,tmp_err_spi = fit_and_check_dists(
                    x=pagg,
                    distributions=distributions,
                    hist_bins=hist_bins,
                    hist_bounds=hist_bounds_spi,
                    return_hist=False,
                    scipy_fit_kwargs={"floc":0},
                    nparams=2,
                    )
            tmp_params_spi = np.array([
                p if len(p)==3 else [*p, np.nan]
                for p in tmp_params_spi
                ])
            params_spi[:,wix,dix,:] = np.asarray(tmp_params_spi)
            err_spi[:,wix,dix,:] = np.asarray(tmp_err_spi).T

            eagg = []
            for s in slcs:
                xe = eff_precip[s]
                if np.count_nonzero(np.isnan(xe))/xe.size > nan_threshold:
                    continue

                samples_spie[wix,dix,0] += 1

                xesum = np.nansum(xe)
                if xesum <= 0:
                    samples_spie[wix,dix,1] += 1
                else:
                    eagg.append(xesum)
            eagg = np.array(eagg)

            tmp_params_spie,tmp_err_spie = fit_and_check_dists(
                    x=eagg,
                    distributions=distributions,
                    hist_bins=hist_bins,
                    hist_bounds=hist_bounds_spie,
                    return_hist=False,
                    scipy_fit_kwargs={"floc":0},
                    nparams=2,
                    )
            tmp_params_spie = np.array([
                p if len(p)==3 else [*p, np.nan]
                for p in tmp_params_spie
                ])
            params_spie[:,wix,dix,:] = np.asarray(tmp_params_spie)
            err_spie[:,wix,dix,:] = np.asarray(tmp_err_spie).T
    return (
        (params_spi, samples_spi, err_spi),
        (params_spie, samples_spie, err_spie),
        )

def get_year_slices(dates, N, M):
    start_date = dates[0]
    end_date = dates[-1]

    slices = []
    end = end_date

    while (end - timedelta(days=365.25 * N)) >= start_date:
        start = end - timedelta(days=365.25 * N)

        i = next(i for i, d in enumerate(dates) if d > start)
        j = next((i for i, d in enumerate(dates) if d > end), len(dates))

        slices.append((i, j))

        end = end.replace(year=end.year - M)

    return slices

def get_ghcnd_nonstationarity(
        zarr_store:Path, station_id:str, spi_args,
        dist_years=30, dist_frequency_years=5, min_samples=28,
        ):
    """
    """
    zs = zarr.open(zarr_store, path=f"/stations/{station_id}", mode="r")
    dates = zs["date"][...]
    dts = dates.astype(datetime).tolist()
    precip = zs["precip"][...]
    eprecip = effect(precip / 25.4) * 25.4
    eprecip[eprecip < 0] = 0

    results = []
    yslcs = get_year_slices(dts, dist_years + 1, dist_frequency_years)
    for ix0, ixf in yslcs:
        tmp_spi,tmp_spie = calc_spi_dists(
            dates=dates[ix0:ixf],
            precip=precip[ix0:ixf],
            eff_precip=eprecip[ix0:ixf],
            **spi_args,
            )
        results.append({
            "start_date":dts[ix0],
            "end_date":dts[ixf-1],
            "spi":{
                "params":tmp_spi[0],
                "samples":tmp_spi[1],
                "err":tmp_spi[2],
                },
            "spie":{
                "params":tmp_spie[0],
                "samples":tmp_spie[1],
                "err":tmp_spie[2],
                },
            "dist_years":dist_years,
            "dist_frequency_years":dist_frequency_years,
            "min_samples":min_samples,
            "station_id":station_id,
            **spi_args,
            })
        print(dates[ix0], dates[ixf-1])
    return results


if __name__=="__main__":
    ghcnd_zarr_path = Path("data/zarr/ghcnd.zarr")

    spi_args = {
        "window_sizes":[15,30,45,60],
        "distributions":[
            "gamma", "gumbel_r", "fisk", "lognorm",
            "logistic", "norm", "weibull_min",
            ],
        "hist_bins":32,
        "hist_bounds_spi":(0, 768),
        "hist_bounds_spie":(0, 768),
        "nan_threshold":.2,
        }

    """ ------------( end normal configuration )------------ """

    sid = "USC00018446"
    r = get_ghcnd_nonstationarity(
        zarr_store=ghcnd_zarr_path,
        #station_id="USC00015465",
        station_id=sid,
        dist_years=30,
        dist_frequency_years=10,
        min_samples=28,
        spi_args=spi_args,
        )
    pkl.dump(r, Path(f"data/nonstationarity/nonst_{sid}.pkl").open("wb"))
