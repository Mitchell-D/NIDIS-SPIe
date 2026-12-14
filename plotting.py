import numpy as np
import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from datetime import datetime

def plot_lines(domain:list, ylines:list, fig_path:Path=None,
               labels:list=[], multi_domain=False, plot_spec={},
               show:bool=False):
    """
    Plot a list of 1-d lines that share a domain and codomain.

    :@param domain: 1-d numpy array describing the common domain
    :@param ylines: list of at least 1 1-d array of data values to plot, which
            must be the same size as the domain array.
    :@param fig_path: Path to the location to store the figure. If None,
            doesn't store an image.
    :@param labels: list of string labels to include in a legend describing
            each line. If fewer labels than lines are provided, the labels
            will apply to the first of the lines.
    :@param multi_domain: If True, domain is assumed to be a list of domains
            corresponding to each of the ylines
    :@param plot_spec: Dictionary of plot options see the geo_plot module
            for plot_spec options, but the defaults are safe.
            Can include 'shaded_intervals': a list of dictionaries with keys
            'start', 'end', 'label' (optional), 'color' (optional), and 'alpha'
    :@param show: if True, shows the image in the matplotlib Agg client.
    """
    plt.clf()
    # Merge provided plot_spec with un-provided default values
    ps = {"xscale":"linear", "legend_font_size":8, "legend_ncols":1,
            "yscale":"linear", "date_format":"%Y-%m-%d",
            "colors":None, "linestyle":None}
    ps.update(plot_spec)

    if multi_domain:
        assert len(domain) == len(ylines)

    # Plot each
    fig, ax = plt.subplots(figsize=ps.get("fig_size"))

    if ps.get("zero_axis"):
        ax.axhline(0, color="black")
    if ps.get("zero_yaxis"):
        ax.axvline(0, color="black")

    colors = ps.get("colors")
    if colors:
        assert len(ylines)<=len(colors)
        if ps.get("cmap"):
            print(f"Warning: colors overriding cmap configuration: {cmap}")

    if cmap:=ps.get("cmap"):
        colors = plt.get_cmap(ps.get("cmap"), len(ylines)+2)
        colors = [colors(c) for c in range(1, len(ylines)+1)]

    linestyle = ps.get("linestyle")
    if linestyle:
        assert len(ylines)<=len(linestyle)
    for i in range(len(ylines)):
        if multi_domain:
            cur_domain = domain[i]
        else:
            cur_domain = domain
        ax.plot(
            cur_domain,
            ylines[i],
            label=labels[i] if len(labels) else "",
            linewidth=ps.get("line_width"),
            linestyle=None if not linestyle else linestyle[i],
            color=None if not colors else colors[i]
            )

    shaded_intervals = ps.get("shaded_intervals")
    if shaded_intervals:
        for interval in shaded_intervals:
            start = interval.get("start")
            end = interval.get("end")
            if start is None or end is None:
                continue

            color = interval.get("color", "gray")
            alpha = interval.get("alpha", 0.3)
            label = interval.get("label")

            ## shade the full vertical extent
            ax.axvspan(start, end, facecolor=color, alpha=alpha)

            # Add text label centered near the top
            if label:
                ## calculate midpoint
                try:
                    mid_x = start + (end - start) / 2
                except TypeError:
                    mid_x = start # Fallback safety

                ## transform uses data coordinates for x, and axes coordinates
                ## (0 to 1) for y
                ax.text(mid_x, 0.98, label,
                    transform=ax.get_xaxis_transform(),
                    horizontalalignment='center',
                    verticalalignment='top',
                    color=interval.get("label_color", "black"),
                    fontsize=interval.get(
                        "label_size", ps.get("label_size", 10)),
                    )

    ax.set_xlabel(ps.get("xlabel"),
            fontsize=ps.get("label_size"))
    ax.set_ylabel(ps.get("ylabel"),
            fontsize=ps.get("label_size"))
    ax.set_title(ps.get("title"),
            fontsize=ps.get("title_size"))
    if ps.get("xrange"):
        ax.set_xlim(*ps.get("xrange"))
    if ps.get("yrange"):
        ax.set_ylim(*ps.get("yrange"))
    ax.set_xscale(ps.get("xscale"))
    ax.set_yscale(ps.get("yscale"))

    if type(cur_domain[0])==datetime:
        ax.xaxis.set_major_formatter(
                mdates.DateFormatter(ps.get("date_format")))
        if ps.get("time_locator"):
            ax.xaxis.set_major_locator({
                "minute":mdates.MinuteLocator,
                "day":mdates.DayLocator,
                "weekday":mdates.WeekdayLocator,
                "month":mdates.MonthLocator,
                }[ps.get("time_locator")](
                    interval=ps.get("time_locator_interval")
                    ))

    if ps.get("xtick_rotation"):
        plt.tick_params(axis="x", **{"labelrotation":ps.get(
            "xtick_rotation")})
    if ps.get("ytick_rotation"):
        plt.tick_params(axis="y", **{"labelrotation":ps.get(
            "ytick_rotation")})
    if len(labels):
        plt.legend(fontsize=ps.get("legend_font_size"),
                   ncol=ps.get("legend_ncols"))
    if ps.get("xtick_align"):
        plt.setp(ax.get_xticklabels(),
                horizontalalignment=ps.get("xtick_align"))

    if ps.get("grid"):
        plt.grid()
    if show:
        plt.show()
    if not fig_path is None:
        fig.savefig(fig_path, bbox_inches="tight", dpi=ps.get("dpi"))
    plt.close()
    return

def plot_lines_multiy(domain, ylines, plot_spec={},
        show=False, fig_path=None):
    """
    Lines on the same plot sharing an x domain, but able to have one of
    multiple independent vertical axes.

    :@param ylines: list of lists such that the first level contains a sub-list
        for each group of lines that share a domain
    :@param plot_spec: Dictionary of plot options. Can include
        'shaded_intervals': a list of dictionaries with keys 'start', 'end',
        'label' (optional), 'color' (optional), 'alpha' (optional),
        'label_color' (optional), and 'label_size' (optional).
    """
    ps = {"fig_size":None, "dpi":200, "spine_increment":.1,
          "date_format":"%Y-%m-%d", "xtick_rotation":30, "ytick_rotation":45,
          "ylabel_position":"center", "ylabel_pad":.2,}
    ps.update(plot_spec)
    if len(domain) != len(ylines[0][0]):
        raise ValueError(
                "Length of 'domain' must match length of each time series.")

    fig,host = plt.subplots(figsize=ps.get("fig_size"))
    fig.subplots_adjust(left=0.2 + ps.get("spine_increment") \
            * (len(ylines) - 1))

    nlines = sum(len(yl) for yl in ylines)

    axes = [host]
    colors = ps.get("line_colors", ["C" + str(i) for i in range(nlines)])
    line_labels = ps.get("line_labels", [""] * nlines)
    line_style = ps.get("line_style", ["-"] * nlines)
    y_labels = ps.get("y_labels", [""] * len(ylines))
    y_ranges = ps.get("y_ranges", [None] * len(ylines))
    y_scales = ps.get("y_scales", ["linear"] * len(ylines))

    assert len(colors) == nlines
    assert len(line_labels) == nlines
    assert len(line_style) == nlines
    assert len(y_labels) == len(ylines)
    assert len(y_ranges) == len(ylines)
    assert len(y_scales) == len(ylines)

    ## Create additional y-axes on the left, offset horizontally
    for i in range(1, len(ylines)):
        ax = host.twinx()
        #ax.spines["left"] = ax.spines["right"]
        if len(ylines) > 2:
            ax.yaxis.set_label_position("left")
            ax.yaxis.set_ticks_position("left")
            ax.spines["left"].set_position(
                ("axes", -1*ps.get("spine_increment") * i)
                )
        else:
            ax.yaxis.set_label_position("right")
            ax.yaxis.set_ticks_position("right")
        ax.set_yscale(y_scales[i])
        #ax.spines["right"].set_visible(False)
        axes.append(ax)

    ## Plot each series
    lc = 0
    lines = []
    for i, (ax, series) in enumerate(zip(axes, ylines)):
        for s in series:
            lines.append(ax.plot(
                domain, s, color=colors[lc], label=line_labels[lc],
                linestyle=line_style[lc]))
            lc += 1
        ax.set_ylabel(
            y_labels[i],
            color=colors[lc-1],
            fontsize=ps.get("label_fontsize"),
            loc=ps.get("ylabel_position"),
            )
        ax.tick_params(axis="y", colors=colors[lc-1],)
        ax.tick_params(axis="y", rotation=ps.get("ytick_rotation"))
        if y_ranges[i] is not None:
            ax.set_ylim(y_ranges[i])

    shaded_intervals = ps.get("shaded_intervals")
    if shaded_intervals:
        for interval in shaded_intervals:
            start = interval.get("start")
            end = interval.get("end")
            if start is None or end is None:
                continue

            color = interval.get("color", "gray")
            alpha = interval.get("alpha", 0.3)
            label = interval.get("label")

            ## shade the full vertical extent on the host axis
            host.axvspan(start, end, facecolor=color, alpha=alpha)

            ## add text label centered near the top
            if label:
                ## calculate midpoint
                try:
                    mid_x = start + (end - start) / 2
                except TypeError:
                    mid_x = start # Fallback safety

                ## transform uses data coordinates for x, and axes
                ## coordinates (0 to 1) for y
                host.text(
                    mid_x,
                    0.98,
                    label,
                    transform=host.get_xaxis_transform(),
                    horizontalalignment='center',
                    verticalalignment='top',
                    color=interval.get("label_color", "black"),
                    fontsize=interval.get(
                        "label_size", ps.get("label_fontsize", 10)
                        )
                    )

    host.grid(ps.get("grid", False), **ps.get("grid_kwargs", {}))
    host.set_xlabel(ps.get("xlabel", ""),
            fontsize=ps.get("label_fontsize"))
    if isinstance(domain[0], datetime):
        host.xaxis.set_major_formatter(
                mdates.DateFormatter(ps.get("date_format")))
    if ps.get("xticks"):
        #print(ps.get("xticks"), len(ps.get("xticks")))
        plt.xticks(range(len(domain)), ps.get("xticks"))
    host.tick_params(axis="x", rotation=ps.get("xtick_rotation"))
    host.legend(
            handles=[l[0] for l in lines],
            labels=line_labels,
            ncol=ps.get("legend_ncols", 1),
            fontsize=ps.get("legend_fontsize"),
            loc=ps.get("legend_loc", "best"),

            )
    if plot_spec.get("time_locator"):
        host.xaxis.set_major_locator({
            "minute":mdates.MinuteLocator,
            "day":mdates.DayLocator,
            "weekday":mdates.WeekdayLocator,
            "month":mdates.MonthLocator,
            }[plot_spec.get("time_locator")](
                interval=plot_spec.get("time_locator_interval")
                ))
    if plot_spec.get("xtick_align"):
        plt.setp(host.get_xticklabels(),
                horizontalalignment=plot_spec.get("xtick_align"))

    if ps.get("hline_kwargs"):
        host.axhline(**ps.get("hline_kwargs"))

    plt.title(ps.get("title", ""),
            fontdict={"fontsize":ps.get("title_fontsize")})
    fig.tight_layout()
    if show:
        plt.show()
    if not fig_path is None:
        fig.savefig(fig_path, bbox_inches="tight", dpi=plot_spec.get("dpi"))
    plt.clf()
    plt.close()

def plot_nested_bars(data_dict:dict, labels:dict={}, plot_error_bars=False,
        bar_colors:list=None, plot_spec:dict={}, show=False, fig_path=None,
        group_order:list=None, bar_order:list=None):
    """
    Plot a bar graph of metrics nested 2 levels deep, with optional error bars.

    :@param data_dict: Dict nested 2 layers deep, where the first layer
        identifies the bar grouping, and the second layer identifies the
        subcategory of a data point within each bar grouping. The second layer
        should map to a number if plot_error_bars is False, or a 2-tuple of
        [data, error_bar_magnitude] if plot_error_bars is True.
    :@param labels: dict of optional labels to replace data_dict keys in the
        legend or x-axis, if the data_dict key matches a labels key
    :@param plot_error_bars: Determines whether to expect a 2-tuple including
        error bar data per bar, as specified above
    :@param plot_spec: Dict of configuration options for the plot
    """
    ps = {
        "xlabel":"", "ylabel":"", "text_size":12, "title":"", "dpi":80,
        "figsize":(12,12), "legend_ncols":1, "line_opacity":1,
        "cmap":"hsv", "label_fontsize":14, "title_fontsize":20,
        "legend_fontsize":14, "bar_spacing":1, "hline":None, "hline_kwargs":{},
        "yscale":"linear",
        }
    ps.update(plot_spec)
    fig,ax = plt.subplots()

    ## group keys
    gkeys = list(data_dict.keys()) if group_order is None else group_order
    ngroups = len(gkeys)
    group_starts = np.arange(ngroups)
    assert all(set(data_dict[k])==set(data_dict[gkeys[0]]) for k in gkeys[1:])
    ## bar keys
    bkeys = list(data_dict[gkeys[0]]) if bar_order is None else bar_order
    cm = matplotlib.cm.get_cmap(ps.get("cmap"), len(bkeys))

    bwidth = ps.get("bar_width", 1/(len(bkeys)+ps.get("bar_spacing")))

    bar_plots = []
    err_plots = []
    offset = 0
    for bix,bk in enumerate(bkeys):
        if plot_error_bars:
            tmp_data = [data_dict[gk][bk][0] for gk in gkeys]
            tmp_err = [data_dict[gk][bk][1] for gk in gkeys]
            ## if bounds are specified separately for (lower, upper)
            if isinstance(tmp_err[0], (list, tuple)):
                tmp_err = list(zip(*tmp_err))
        else:
            tmp_data = [data_dict[gk][bk] for gk in gkeys]
            tmp_err = None
        bar_plots.append(ax.bar(
                group_starts + offset,
                tmp_data,
                color=cm(bix) if bar_colors is None else bar_colors[bix],
                width=bwidth,
                label=labels.get(bk,bk),
                ))
        if plot_error_bars:
            err_plots.append(ax.errorbar(
                    group_starts + offset,
                    tmp_data,
                    yerr=tmp_err,
                    fmt=ps.get("err_fmt","o"),
                    color=ps.get("err_color","black"),
                    ))
        offset += bwidth

    if ps.get("hline"):
        plt.axhline(ps.get("hline"), **ps.get("hline_kwargs"))

    ax.set_xticks(
            group_starts+bwidth/2, [labels.get(gk,gk) for gk in gkeys],
            rotation=ps.get("xtick_rotation", 0),
            fontsize=ps.get("xtick_fontsize", ps.get("label_fontsize")),
            )
    ax.set_yscale(ps.get("yscale"))
    plt.yticks(fontsize=ps.get("label_fontsize"))

    ax.set_xlabel(ps.get("xlabel"), fontsize=ps.get("label_fontsize"))
    ax.set_ylabel(ps.get("ylabel"), fontsize=ps.get("label_fontsize"))
    if not ps.get("ylim") is None:
        ax.set_ylim(*ps.get("ylim"))
    ax.set_title(ps.get("title"), fontsize=ps.get("title_fontsize"))
    ax.legend(ncol=ps.get("legend_ncols"), fontsize=ps.get("legend_fontsize"))

    if show:
        plt.show()
    if fig_path:
        fig.set_size_inches(*ps.get("figsize"))
        fig.savefig(fig_path.as_posix(),bbox_inches="tight",dpi=ps.get("dpi"))
    plt.close()
    return

def plot_bars_with_lines(
    domain, bars, lines, fig_path=None, show=True,
    line_labels=None, plot_spec=None
    ):
    """
    Plot a bar graph with multiple overlaid line plots sharing an x-axis.

    Parameters
    ----------
    domain : 1d array-like
        Shared x-axis values.
    bars : 1d array-like
        Bar magnitudes.
    lines : list of 1d array-like
        Line series to overlay on the bar graph.
    fig_path : str or Path, optional
        Path to save the figure. Defaults to None.
    show : bool, default=True
        Whether to display the plot interactively.
    line_labels : list of str, optional
        Legend labels for each line series.
    plot_spec : dict, optional
        Dictionary of cosmetic plotting options.


    Returns
    -------
    fig : matplotlib.figure.Figure
        The generated figure.
    ax : matplotlib.axes.Axes
        Primary axes containing the bars and lines (or bars only
        when secondary_y=True).
    """

    # Convert inputs to numpy arrays
    domain = np.asarray(domain)
    bars = np.asarray(bars)
    lines = [np.asarray(line) for line in lines]

    # Default plotting specifications
    ps = {
        "title": None,
        "xlabel": None,
        "ylabel": None,
        "yscale": "linear",
        "figsize": (12, 6),
        "bar_color": "steelblue",
        "bar_alpha": 0.6,
        "bar_width": None,
        "line_cmap": "tab10",
        "line_width": 2.0,
        "line_styles": None,
        "line_markers": None,
        "grid": True,
        "legend": True,
        "legend_loc": "best",
        "dpi": 300,
        "secondary_y": False,
        "secondary_yscale": "linear",
    }

    if plot_spec is not None:
        ps.update(plot_spec)

    # Validate inputs
    if domain.ndim != 1 or bars.ndim != 1:
        raise ValueError("domain and bars must be 1D arrays.")

    if len(domain) != len(bars):
        raise ValueError("domain and bars must have the same length.")

    if not lines:
        lines = []

    for i, line in enumerate(lines):
        if line.ndim != 1:
            raise ValueError(f"Line {i} must be a 1D array.")
        if len(line) != len(domain):
            raise ValueError(
                f"Line {i} has length {len(line)}, "
                f"but domain has length {len(domain)}."
            )

    if line_labels is not None and len(line_labels) != len(lines):
        raise ValueError("line_labels must have one label per line.")

    # Set default labels
    if line_labels is None:
        line_labels = [None] * len(lines)

    # Create figure and axes
    fig, ax = plt.subplots(figsize=ps["figsize"])

    # Plot bars
    if ps["bar_width"] is not None:
        bar_width = ps["bar_width"]
    elif len(domain) > 1:
        bar_width = 0.8 * np.min(np.diff(np.sort(domain)))
    else:
        bar_width = 0.8

    ax.bar(domain, bars, width=bar_width, color=ps["bar_color"],
           alpha=ps["bar_alpha"], label="Bars", zorder=1,)

    # Configure line colors
    cmap = plt.get_cmap(ps["line_cmap"])
    n_lines = len(lines)

    if n_lines > 0:
        colors = cmap(np.linspace(0, 1, n_lines))
    else:
        colors = []

    # Choose primary or secondary axes for lines
    if ps["secondary_y"]:
        line_ax = ax.twinx()
        line_ax.set_yscale(ps["secondary_yscale"])
    else:
        line_ax = ax

    # Plot lines
    for i, (line, label, color) in enumerate(
        zip(lines, line_labels, colors)
    ):
        style = (
            ps["line_styles"][i]
            if ps["line_styles"] is not None
            else "-"
        )
        marker = (
            ps["line_markers"][i]
            if ps["line_markers"] is not None
            else None
        )

        line_ax.plot(
            domain,
            line,
            color=color,
            linewidth=ps["line_width"],
            linestyle=style,
            marker=marker,
            label=label or f"Line {i + 1}",
            zorder=3,
        )

    # Configure axes
    ax.set_xlabel(ps["xlabel"])
    ax.set_ylabel(ps["ylabel"])
    ax.set_yscale(ps["yscale"])

    if line_ax is not ax:
        line_ax.set_ylabel(ps.get("secondary_ylabel", "Line values"))

    ax.set_title(ps["title"])

    if ps["grid"]:
        ax.grid(True, alpha=0.3, zorder=0)

    # Combine legends from both axes if necessary
    if ps["legend"]:
        handles, labels = ax.get_legend_handles_labels()

        if line_ax is not ax:
            line_handles, line_names = (
                line_ax.get_legend_handles_labels()
            )
            handles += line_handles
            labels += line_names

        if handles:
            ax.legend(handles, labels, loc=ps["legend_loc"])

    fig.tight_layout()

    # Save figure if requested
    if fig_path is not None:
        fig.savefig(
            Path(fig_path),
            dpi=ps["dpi"],
            bbox_inches="tight",
        )

    # Display figure if requested
    if show:
        plt.show()

    return fig, ax

def plot_scatter(x, y, size=None, color=None, plot_spec={},
        fig_path=None, show=False):
    """
    basic scatterplot using my plot_spec standard
    """
    ps = {"xlabel":"", "ylabel":"", "marker_size":4, "dpi":200, "cmap":"jet",
            "text_size":12, "title":"", "norm":"linear", "marker":"o",
            "cbar_shrink":1., "linewidths":2, "title_fontsize":14,
            "legend_fontsize":14, "tick_fontsize":10, "legend_ncols":1}
    ps.update(plot_spec)
    plt.rcParams.update({"font.size":ps["text_size"]})

    fig, ax = plt.subplots(figsize=ps.get("fig_size"))
    ax.scatter(
            x=x, y=y, s=size, c=color,
            marker=ps.get("marker"),
            cmap=ps.get("cmap"),
            vmin=ps.get("vmin"),
            norm=ps.get("norm"),
            vmax=ps.get("vmax"),
            linewidths=ps.get("linewidths"), ## marker edges
            )
    ax.set_xlabel(ps.get("xlabel"), fontsize=ps.get("label_fontsize"))
    ax.set_ylabel(ps.get("ylabel"), fontsize=ps.get("label_fontsize"))
    ax.set_title(ps.get("title"), fontsize=ps.get("title_fontsize"))
    #ax.legend(ncol=ps.get("legend_ncols"), fontsize=ps.get("legend_fontsize"))
    ax.tick_params(axis='both',which='major',labelsize=ps.get("tick_fontsize"))
    ax.tick_params(axis='both',which='minor',labelsize=ps.get("tick_fontsize"))

    if show:
        plt.show()
    if fig_path:
        fig.savefig(fig_path.as_posix(),bbox_inches="tight",dpi=ps.get("dpi"))
    plt.close()

def plot_timeseries(data, plot_spec, show=False, fig_path=None):
    """
    Plot multiple time series using a configurable pane / y-axis
    group hierarchy.

    Parameters
    ----------
    data : pandas.DataFrame
        Time-indexed DataFrame. Each column represents a series.

    plot_spec : dict
        Plot configuration. See the example configuration.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : list
        Primary matplotlib Axes objects, one per pane.
    """

    fig_spec = plot_spec.get("figure", {})
    x_spec = plot_spec.get("x", {})
    panes = plot_spec["panes"]

    n_panes = len(panes)

    # Determine pane heights.
    height_ratios = [
        pane.get("height_ratio", 1)
        for pane in panes
        ]

    fig, axes = plt.subplots(
        n_panes,
        1,
        figsize=fig_spec.get("figsize", (12, 8)),
        sharex=fig_spec.get("share_x", True),
        gridspec_kw={"height_ratios": height_ratios},
        constrained_layout=fig_spec.get(
            "constrained_layout", False
            ),
        )

    # Normalize axes to a list.
    if n_panes == 1:
        axes = [axes]

    # Figure title.
    if fig_spec.get("title"):
        fig.suptitle(
            fig_spec["title"],
            fontsize=fig_spec.get("title_size", 14),
            )

    for pane_idx, (ax, pane) in enumerate(zip(axes, panes)):

        y_groups = pane["y_groups"]
        pane_handles,pane_labels = [],[]

        ax.set_title(pane.get("title", ""))

        # Configure each independent y-axis group.
        for group_idx, group in enumerate(y_groups):

            if group_idx == 0:
                # First group: primary left axis.
                group_ax = ax

            elif group_idx == 1:
                # Second group: right axis.
                group_ax = ax.twinx()

            else:
                # Additional groups: outward-offset left axes.
                group_ax = ax.twinx()

                group_ax.spines["right"].set_visible(False)

                group_ax.spines["left"].set_visible(True)
                group_ax.spines["left"].set_position(
                    ("outward", 55 * (group_idx - 1))
                    )

                group_ax.yaxis.set_label_position("left")
                group_ax.yaxis.tick_left()

            # Configure spine and tick position.
            if group_idx == 0:
                group_ax.yaxis.tick_left()
                group_ax.yaxis.set_label_position("left")

            elif group_idx == 1:
                group_ax.yaxis.tick_right()
                group_ax.yaxis.set_label_position("right")

            # Axis label.
            if group.get("label"):
                group_ax.set_ylabel(
                    group["label"],
                    color=group.get("color", "black"),
                    )

            # Axis limits.
            if group.get("limits"):
                group_ax.set_ylim(*group["limits"])

            # Tick and spine colors.
            axis_color = group.get("color")

            if axis_color:
                group_ax.tick_params(
                    axis="y",
                    colors=axis_color,
                    )

                if group_idx == 0:
                    group_ax.spines["left"].set_color(axis_color)

                else:
                    group_ax.spines["left" if group_idx > 1
                                    else "right"].set_color(
                        axis_color
                        )

                group_ax.yaxis.label.set_color(axis_color)

            # Plot individual series.
            for series in group["series"]:

                key = series["key"]
                if key not in data.keys():
                    continue

                line_options = {
                    "label": series.get("label", key),
                    "color": series.get("color"),
                    "linestyle": series.get("linestyle", "-"),
                    "linewidth": series.get("linewidth", 1.5),
                    "alpha": series.get("alpha", 1.0),
                    "marker": series.get("marker", None),
                    }

                # Remove unspecified color to use matplotlib cycle.
                if line_options["color"] is None:
                    del line_options["color"]

                group_ax.plot(
                    data.index,
                    data[key],
                    **line_options,
                    )

            # Optional grid configuration.
            if group.get("grid", False):
                group_ax.grid(
                    True,
                    axis="y",
                    alpha=group.get("grid_alpha", 0.3),
                    )

            ## collect legend entries
            h,l = group_ax.get_legend_handles_labels()
            pane_handles.extend(h)
            pane_labels.extend(l)

        # Render combined per-pane legend on the topmost twinx axis.
        if pane.get("legend", True) and pane_handles:
            legend_spec = pane["legend"] \
                    if isinstance(pane.get("legend"), dict) \
                    else {}
            group_ax.legend(
                pane_handles,
                pane_labels,
                loc=legend_spec.get("loc", "upper right"),
                ncol=legend_spec.get("ncol", 1),
                fontsize=legend_spec.get("fontsize", "small"),
                framealpha=legend_spec.get("framealpha", 0.8),
                )

        # Pane-specific settings.
        if pane.get("grid", True):
            ax.grid(
                True,
                axis="x",
                alpha=0.3,
                )

        # Hide x labels except on bottom pane.
        if pane_idx != n_panes - 1:
            ax.tick_params(
                axis="x",
                labelbottom=False,
                )

    # Shared x-axis configuration.
    if x_spec.get("label"):
        axes[-1].set_xlabel(x_spec["label"])

    if x_spec.get("formatter"):
        axes[-1].xaxis.set_major_formatter(
            x_spec["formatter"]
            )

    if x_spec.get("rotation") is not None:
        plt.setp(
            axes[-1].get_xticklabels(),
            rotation=x_spec["rotation"],
            )

    # Figure-level spacing.
    fig.subplots_adjust(
        hspace=plot_spec.get("hspace", 0.25),
        left=plot_spec.get("left", 0.12),
        right=plot_spec.get("right", 0.88),
        )

    if show:
        plt.show()
    if not fig_path is None:
        fig.savefig(
            fig_path,
            bbox_inches="tight",
            dpi=fig_spec.get("dpi", 120),
            )

    return fig, axes
