#!/usr/bin/envs python3
from scipy import stats
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mpcrs
import cartopy.crs as ccrs
import cartopy.feature as cft
from matplotlib.colors import LinearSegmentedColormap
from datetime import datetime

white_gist_earth = LinearSegmentedColormap.from_list('white_gist_earth', [
    (0,     (1,        1,        1       )),
    (1e-20, (0.965882, 0.915975, 0.913378)),
    (0.2,   (0.772885, 0.646409, 0.444171)),
    (0.4,   (0.568932, 0.677541, 0.340330)),
    (0.6,   (0.249216, 0.576471, 0.342046)),
    (0.8,   (0.143740, 0.396564, 0.488306)),
    (1,     (0.013067, 0.000000, 0.348089)),
    ], N=256)

rgas = 287.
rv = 461.6
cp = 7. * rgas / 2.
rcv = rgas/(cp - rgas)

def compress_expnames(expnames, sep='.'):
    from collections import OrderedDict
    """
    Compress experiment names by prefix.
    Repeated prefixes are kept once with concatenated indices.

    Example:
    ['base15km', 'superobhyd15km.0', 'superobhyd15km.1']
    -> 'base15km_superobhyd15km.01'
    """
    prefixes = OrderedDict()

    for name in expnames:
        if sep in name:
            prefix, idx = name.rsplit(sep, 1)
            prefixes.setdefault(prefix, []).append(idx)
        else:
            prefixes.setdefault(name, [])

    parts = []
    for prefix, indices in prefixes.items():
        if indices:
            parts.append(f"{prefix}{sep}{''.join(indices)}")
        else:
            parts.append(prefix)

    return "_".join(parts)

def get_dates(sdate, edate, hint):
    """
      Create a series of Pandas datetime based on
        sdate: start date in YYYYMMDDHH
        edate: end date in YYYYMMDDHH
        hint: interval in hours
    """
    date1 = pd.to_datetime(sdate,format='%Y%m%d%H')
    date2 = pd.to_datetime(edate,format='%Y%m%d%H')
    delta = timedelta(hours=hint)
    dates = pd.date_range(start=date1, end=date2, freq=delta)
    return dates

def get_minmax(da):
    return np.nanmin(da), np.nanmax(da), np.unravel_index(np.nanargmin(da), da.shape), np.unravel_index(np.nanargmax(da), da.shape)

def plt_hist2d(dataframe, x, y, axis, save, savename, **kwargs):
    x_data = dataframe[x]
    y_data = dataframe[y]
    xlbstr = kwargs.get('xlb', x)
    ylbstr = kwargs.get('ylb', y)
    in_log = kwargs.get('in_log', False)

    vmin = np.percentile(x_data, 1.)
    vmax = np.percentile(x_data, 99.)
    valmin = kwargs.get('vmin', vmin)
    valmax = kwargs.get('vmax', vmax)

    show_stats = kwargs.get('stats', False)
    show_regline = kwargs.get('reg_line', False)
    figsize = kwargs.get('figsize', (4, 4))
    quality = kwargs.get('dpi', 300)
    
    hist2d, x_edge, y_edge = np.histogram2d(
        x_data,
        y_data,
        bins=axis,
    )

    cnlvs = np.linspace(0, hist2d.max(), 256)
    clrnorm = mpcrs.BoundaryNorm(cnlvs, len(cnlvs), extend='max')

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_position([0.15, 0.12, 0.8, 0.8])
    cn = ax.contourf(axis[:-1], axis[:-1], hist2d.swapaxes(0,1),
                     levels=cnlvs, norm=clrnorm, cmap=white_gist_earth,
                     extend='max',)
    plt.plot(
        [valmin, valmax],
        [valmin, valmax],
        color='gray',
        linewidth=2,
        linestyle='--'
    )
    plt.xlim(valmin, valmax)
    plt.ylim(valmin, valmax)

    if in_log:
        ax.set_xscale('log')
        ax.set_yscale('log')
    ax.set_aspect('equal')

    plt.grid(alpha=0.5)
    plt.xlabel(xlbstr, fontsize=12)
    plt.ylabel(ylbstr, fontsize=12)

    # Calculate statistics and place it on the top-left corner
    slope, intercept, r, p, se = stats.linregress(x_data, y_data)
    r_squared = r ** 2
    bias = np.mean(y_data) - np.mean(x_data)
    rbias = bias/np.mean(x_data)
    ssize = len(x_data)
    rmse = np.sqrt(np.mean((y_data - x_data) ** 2))
    stats_dict = {
        'Counts': str("%.0f" % ssize),
        'Absolute Bias': str("%.3f" % bias),
        'Relative Bias': str("%.3f" % rbias),
        'RMSE': str("%.3f" % rmse),
        # 'R': str("%.3f" % r),
        'R$^{2}$': str("%.3f" % r_squared),
    }
    regstats_dict = {
        'Intercept': str("%.3f" % intercept),
        'Slope': str("%.3f" % slope),
    }
    
    x_pos = 0.012
    y_pos = 1.02
    if show_stats:
        for key in stats_dict.keys():
            stat_str = '%s= %s' % (key, stats_dict[key])
            y_pos = y_pos - 0.05
            ax.annotate(stat_str, (x_pos, y_pos), ha='left', va='center', 
                        fontsize=12, xycoords='axes fraction')
    if show_regline:
        for key in regstats_dict.keys():
            stat_str = '%s= %s' % (key, regstats_dict[key])
            y_pos = y_pos - 0.05
            ax.annotate(stat_str, (x_pos, y_pos), ha='left', va='center', 
                        fontsize=12, xycoords='axes fraction')
        plt.plot(axis, intercept + slope * axis, 'k')
    
    #cb = plt.colorbar(cn, orientation='horizontal', fraction=0.03, aspect=30, 
    #                  pad=0.12, extend='max', ticks=cnlvs[::50])
    #cb.ax.minorticks_off()
    #cb.ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0),
    #                       useMathText=True)

    if save:
        plt.savefig(savename, dpi=quality)
        plt.close(fig)
    return

def diag_mpasds(ds, delz):
    attrs_dict = {
        'temp': {'units': 'K', 'long_name': 'air temperature'},
        'lwp': {'units': 'g/m^2', 'long_name': 'liquid water path'},
        'iwp': {'units': 'g/m^2', 'long_name': 'ice water path'},
        'rain': {'units': 'mm', 'long_name': 'accumulated precipitation'},
        'qt': {'units': 'kg/kg', 'long_name': 'total mixing ratio'},
        'pwv': {'units': 'kg/m^2', 'long_name': 'precipitable water vapor'}
    }

    exist_theta = False
    exist_qv_rho = False
    # Add temp def theta_to_temp(ds):
    if 'theta' in ds.data_vars:
        exist_theta = True
    if 'qv' in ds.data_vars and 'rho' in ds.data_vars:
        exist_qv_rho = True
        ds['pwv'] = (ds['qv'] * ds['rho'] * delz).sum(dim='nVertLevels')
    if exist_theta:
        if exist_qv_rho:
            qv = np.where(ds['qv'] < 0, 0., ds['qv'])
            theta_m = (1 + rv / rgas * qv) * ds['theta']
            exner = ((rgas / 100000.) * (ds['rho'] * theta_m)) ** rcv
            temperature = theta_m * exner
        ds['temp'] = temperature

    wmr_list = ['qc', 'qr', 'qs', 'qi', 'qg']
    liq_list = ['qc', 'qr']
    ice_list = ['qs', 'qi', 'qg']
    rain_list = ['rainc', 'rainnc']
    
    if all(mr in ds.data_vars for mr in wmr_list):
        tmpvar = 0.
        for mr in wmr_list:
            tmpvar += ds[mr]
        ds['qt'] = tmpvar

    if all(mr in ds.data_vars for mr in liq_list):
        tmpvar = 0.
        # Calculate liquid/ice water path in kg/m2 and convert to g/m2
        for mr in liq_list:
            tmpvar += (ds[mr] * ds['rho'] * delz).sum(dim='nVertLevels') * 1000.
        ds['lwp'] = tmpvar

    if all(mr in ds.data_vars for mr in ice_list):
        tmpvar = 0.
        for mr in ice_list:
            tmpvar += (ds[mr] * ds['rho'] * delz).sum(dim='nVertLevels') * 1000.
        ds['iwp'] = tmpvar

    if all(var in ds.data_vars for var in rain_list):
        ds['rain'] = ds['rainc'] + ds['rainnc']

    for var, attr in attrs_dict.items():
        if var in ds.data_vars:
            ds[var] = ds[var].assign_attrs(attr)

    return ds

def outermost_no_holes(geom):
    from shapely.geometry import Polygon, MultiPolygon
    if geom.geom_type == 'Polygon':
        return Polygon(geom.exterior)
    elif geom.geom_type == 'MultiPolygon':
        largest = max(geom.geoms, key=lambda p: p.area)
        return Polygon(largest.exterior)
    else:
        return geom

def plot_mpas2d(da, ax=None, regions=None, colormap=None,
                projection=ccrs.PlateCarree(), **kwargs):
    '''
      da : 2D ux.UxDataArray
      ax : existing cartopy axis (optional)
    '''

    if ax is not None:
        plot_panels = True
    else:
        plot_panels = False
        
    plotdiff = kwargs.get('plotdiff', False)
    varmin = kwargs.get('vmin', None)
    varmax = kwargs.get('vmax', None)
    figsize = kwargs.get('figsize', (5, 4))
    extent = kwargs.get('extent', None)
    axes_pos = kwargs.get('axes_pos', [0.05, 0.1, 0.85, 0.8])
    latlonlb = kwargs.get('latlonlb', False)
    gridline = kwargs.get('gridline', False)
    title = kwargs.get('title', None)

    plot_cbar = kwargs.get('colorbar', False)
    user_cb_opt = kwargs.get('cb_opt', {})
    default_cb_opt = dict(
        orientation="vertical",
        extend='max',
        fraction=0.03,
        pad=0.04,
        label='',
    )
    cb_opt = default_cb_opt | user_cb_opt

    cmap = plt.get_cmap(colormap)

    if plotdiff:
        if cb_opt['extend'] == 'max':
            cb_opt['extend'] = 'both'
    else:
        if da.name in ['refl10cm_max', 'lwp', 'iwp', 'rain', 'rainc', 'rainnc']:
            cmap.set_under('white')
            if da.name.startswith('rain'):
                varmin = 0.05

    if varmax is None:
        varmax = da.quantile(.99).data
    if varmin is None:
        varmin = da.quantile(.01).data
        if varmin == 0.:
            cmap.set_under('white')
            varmin = (varmax - varmin)/100.

    # -------------------------
    # Create axes only if needed
    # -------------------------
    if not plot_panels:
        fig, ax = plt.subplots(
            figsize=figsize,
            subplot_kw=dict(projection=projection),
            gridspec_kw=dict(
                left=axes_pos[0],
                right=axes_pos[0]+axes_pos[2],
                bottom=axes_pos[1],
                top=axes_pos[1]+axes_pos[3]
            )
        )
    else:
        fig = ax.figure

    # -------------------------
    # Extent
    # -------------------------
    if extent is None:
        lonData = ((da.uxgrid.face_lon + 180) % 360) - 180
        latData = da.uxgrid.face_lat
        extent = (
            lonData.min().item(),
            lonData.max().item(),
            latData.min().item(),
            latData.max().item()
        )

    ax.set_extent(extent, crs=projection)
    ax.add_feature(cft.BORDERS.with_scale('50m'), color='grey', linestyle='--', linewidth=0.5)
    ax.add_feature(cft.STATES.with_scale('50m'), edgecolor='grey', linewidth=0.5)
    ax.coastlines()

    plotdata = da.to_raster(ax=ax)

    img = ax.imshow(
        plotdata,
        vmin=varmin,
        vmax=varmax,
        cmap=cmap,
        origin="lower",
        extent=ax.get_xlim() + ax.get_ylim()
    )

    if regions is not None:
        ax.add_geometries(regions.geometry, crs=projection,
                          edgecolor='magenta', facecolor='none')

    # colorbar tied to this axis
    if plot_cbar:
        fig.colorbar(img, ax=ax, **cb_opt)

    if latlonlb:
        gl = ax.gridlines(draw_labels=True, dms=True,
                          x_inline=False, y_inline=False)
        gl.right_labels = False
        gl.top_labels = False
        gl.xlines = gridline
        gl.ylines = gridline

    ax.set_title(title, loc='right')

    maxminstr = f'Min={np.nanmin(plotdata):.2f}, Max={np.nanmax(plotdata):.2f}'
    ax.annotate(maxminstr, (0.5, -0.04),
                ha='center', va='center',
                fontsize=12, xycoords='axes fraction')

    return ax, img

def select_cells_in_regions(da, regions, projection=ccrs.PlateCarree()):
    regions = regions.set_crs("EPSG:4326", allow_override=True)
    regions_proj = regions.to_crs(projection)

    region_geom = regions_proj.geometry.union_all()

    cells = da.uxgrid.to_geodataframe(engine='geopandas')
    cells = cells.set_crs("EPSG:4326", allow_override=True)
    cells_proj = cells.to_crs(projection)
    cells_proj["centroid"] = cells_proj.geometry.centroid

    mask = cells_proj["centroid"].within(region_geom)
    cells_in_region = cells_proj[mask]
    
    cell_indices = cells_in_region.index.values

    return da.isel(n_face=cell_indices)