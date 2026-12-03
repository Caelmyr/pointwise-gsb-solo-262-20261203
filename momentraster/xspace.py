"""Spatial sheet images made directly from measured field positions and induction."""

from dataclasses import dataclass

import numpy as np

from .magnetics import PhysicalGrid, receiver_gain
from .receive import Receive
from .tracking import Geometry
from .units import Invalid, choice, integer, real, setting_fields


@dataclass(frozen=True)
class SpatialOptions:
    grid: PhysicalGrid
    lower_relative_speed: float
    minimum_points: int
    direction: str
    receiver: str | None

    @classmethod
    def create(cls,native,geometry,raw,fine=True):
        defined=setting_fields(raw,('width','height','min_relative_speed','minimum_hits','direction','receiver','extents_mm'),'Measured image gridding')
        roll=geometry.sweep(0)
        original_ranges=np.asarray(roll.physical_sheet_bounds)
        chosen=defined.get('extents_mm')
        if chosen is not None:
            if not isinstance(chosen,list) or len(chosen)!=4:
                raise Invalid('A physical image window requires xmin, xmax, ymin and ymax in mm.')
            floor,ceil,ymin,ymax=[real(value,'Surveyed extent',-10000.,10000.) for value in chosen]
            if not floor<ceil or not ymin<ymax:
                raise Invalid('A physical image window needs positive width and height.')
            if not original_ranges[0,0]-.9<=floor<ceil<=original_ranges[1,0]+.9 or not original_ranges[0,1]-.9<=ymin<ymax<=original_ranges[1,1]+.9:
                raise Invalid('The requested image window cannot extend beyond the surveyed physical scan footprint.')
        else:
            (floor,ymin),(ceil,ymax)=original_ranges
            floor,ceil=floor+.06,ceil-.06
        width=defined.get('width',42 if fine else 24)
        height=defined.get('height',max(8,len(native.parts['row_station_mm'])*2-1) if fine else 13)
        grid=PhysicalGrid.initialize((floor,ceil),(ymin,ymax),width,height)
        return cls(grid,real(defined.get('min_relative_speed',.12),'Relative scan speed for dividing induction',.025,.80),
                   integer(defined.get('minimum_hits',3),'Minimum independent supported samples at an image cell',1,60),
                   choice(defined.get('direction','both'),'Physical center-crossing direction',('increasing x','decreasing x','both')),
                   defined.get('receiver'))


@dataclass
class Accumulator:
    value: np.ndarray
    second: np.ndarray
    take: np.ndarray
    square: np.ndarray
    hits: np.ndarray
    speed: np.ndarray

    @classmethod
    def allocate(cls,grid):
        blank=np.zeros(grid.size)
        return cls(blank.copy(),blank.copy(),blank.copy(),blank.copy(),blank.astype(int),blank.copy())

    def record(self,grid,positions,values,scans,sigma):
        x=(positions[:,0]-grid.x[0])/(grid.x[1]-grid.x[0])
        y=(positions[:,1]-grid.y[0])/(grid.y[1]-grid.y[0])
        lower=np.floor(np.column_stack((x,y))).astype(int)
        dy,dx=grid.shape
        for offset_x,offset_y in ((0,0),(1,0),(0,1),(1,1)):
            a,b=lower[:,0]+offset_x,lower[:,1]+offset_y
            use=(a>=0)&(a<dx)&(b>=0)&(b<dy)
            if not use.any():
                continue
            available=(1-abs(x[use]-a[use]))*(1-abs(y[use]-b[use]))
            keep=available>1e-6
            which=np.flatnonzero(use)[keep]
            used_weights=available[keep]/np.maximum(sigma[which]**2,1e-15)
            target=b[which]*dx+a[which]
            for destination,source in ((self.value,values[which]*used_weights),
                                       (self.second,values[which]**2*used_weights),
                                       (self.take,used_weights),(self.square,used_weights**2),
                                       (self.hits,np.ones(len(which),int)),(self.speed,abs(scans[which])*used_weights)):
                np.add.at(destination,target,source)

    def output(self,grid,minimum):
        required=self.hits>=minimum
        active=self.take>0
        average=np.zeros(grid.size)
        np.divide(self.value,self.take,where=active,out=average)
        square=np.zeros_like(average)
        np.divide(self.second,self.take,where=active,out=square)
        uncertainty=np.sqrt(np.maximum(square-average**2,0.))
        available=np.zeros_like(average)
        np.divide(self.take**2,self.square,where=self.square>0,out=available)
        physical_speed=np.zeros_like(average)
        np.divide(self.speed,self.take,where=active,out=physical_speed)
        targets=grid.shape
        return RasterImage(grid,average.reshape(targets),uncertainty.reshape(targets),required.reshape(targets),
                           self.hits.reshape(targets),available.reshape(targets),physical_speed.reshape(targets))


@dataclass(frozen=True)
class RasterImage:
    grid: PhysicalGrid
    values: np.ndarray
    spread: np.ndarray
    mask: np.ndarray
    hits: np.ndarray
    effective: np.ndarray
    speed: np.ndarray

    def public(self):
        return self.grid.public()|{'image':self.values.tolist(),'support':self.mask.tolist(),
                    'supported_original_contributions':self.hits.tolist(),'effective_contributing_samples':self.effective.tolist(),
                    'sample_estimates_std':self.spread.tolist(),'mean_physical_speed_mm_s':self.speed.tolist(),
                    'quantity':'signed differential moment per millimetre','unit':'Calibrated moment-rate equivalent per mm'}

    def summary(self):
        ok=self.mask
        areas=float(self.grid.cell_mm2*ok.sum())
        selected=self.values[ok]
        if not ok.any():
            return {'observed_area_mm2':areas,'covered_cells':0}
        return {'observed_area_mm2':areas,'covered_cells':int(ok.sum()),
                'recorded_voltage_contributions':int(self.hits[ok].sum()),
                'covered_value_range':[float(selected.min()),float(selected.max())],
                'observed_minimum_sample_count':int(self.hits[ok].min()),
                'median_supported_scan_speed_mm_s':float(np.median(self.speed[ok]))}


def _in_direction(velocity,which):
    if which=='both':
        return np.ones(len(velocity),bool)
    if which=='increasing x':
        return velocity>0
    return velocity<0


def make_xspace(native,band,raw=None,which_sweeps=None):
    geometry=Geometry(native,band)
    receive=Receive(native,band)
    options=SpatialOptions.create(native,geometry,raw)
    grid=options.grid
    source=Accumulator.allocate(grid)
    indices=range(len(native.sweeps)) if which_sweeps is None else which_sweeps
    preferred=range(len(native.receivers)) if options.receiver is None else (native.receiver(options.receiver)[0],)
    peak=0.
    support_rows=[]
    min_speed=native.drives[band].half_span_mm*2*np.pi*native.drives[band].hz*options.lower_relative_speed
    for si in indices:
        actual=geometry.sweep(si)
        count=0
        qualified=0
        for row,track in enumerate(actual.tracks):
            vx=track.velocity[:,0]
            speed=abs(vx)>=min_speed
            direction=_in_direction(vx,options.direction)
            physical=speed&track.known&direction
            for ci in preferred:
                recorded=receive.line(si,row,ci)
                mask=recorded.support&physical
                if not mask.any():
                    continue
                source_gain=receiver_gain(native.receivers[ci],track.model[mask])
                derivative=recorded.signal_uv[mask]/vx[mask]/source_gain
                scan_std=recorded.blank.measured_noise_uv/abs(vx[mask])/source_gain
                source.record(grid,track.model[mask],derivative,vx[mask],scan_std)
                count+=int(mask.sum())
                qualified+=int(mask.any())
                peak=max(peak,float(abs(vx[mask]).max()))
        support_rows.append({'sweep':native.sweeps[si].public(),'physical_hit_count':count,'available_lines_by_coil':qualified})
    plane=source.output(grid,options.minimum_points)
    if not plane.mask.any():
        raise Invalid('The observed speed and probe support leave no measured spatial cells in this view.')
    return plane,{'band':native.drives[band].public(),'source_support':support_rows,
                 'qualification_choice':options.direction,'qualified_speed_minimum_mm_s':min_speed,
                 'largest_physical_speed_used_mm_s':peak,'summary':plane.summary()}


def xspace_report(archive,band,options=None):
    picture,detail=make_xspace(archive,band,options)
    return detail|{'image':picture.public(),
                   'interpretation':'Measured voltage divided by signed local x velocity and coil response before physical gridding.'}


def direction_comparison(archive,band,options=None):
    opts=dict(options or {})
    rising,rise_notes=make_xspace(archive,band,opts|{'direction':'increasing x'})
    falling,fall_notes=make_xspace(archive,band,opts|{'direction':'decreasing x'})
    both=rising.mask&falling.mask
    if both.sum()<12:
        raise Invalid('The two measured physical directions share insufficient spatial support.')
    observed=rising.values-falling.values
    rmean=rising.values[both].mean()
    fmean=falling.values[both].mean()
    std_num=float(np.sqrt(np.mean(observed[both]**2)))
    value=float(np.corrcoef(rising.values[both],falling.values[both])[0,1]) if np.ptp(rising.values[both])*np.ptp(falling.values[both])>0 else 0.
    only_up=rising.mask&~falling.mask
    only_down=falling.mask&~rising.mask
    support={'common':int(both.sum()),'only_increasing':int(only_up.sum()),'only_decreasing':int(only_down.sum()),
             'outside_supported_direction':int((~(rising.mask|falling.mask)).sum())}
    grid=rising.grid.public()
    return {'actual_detail_increasing':rise_notes,'actual_detail_decreasing':fall_notes,'physical_direction_counts':support,
            'shared_RMS_signed_spread':std_num,'shared_real_image_agreement_coefficient':value,
            'average_signed_direction_difference':float(rmean-fmean),
            'increasing_image':rising.public(),'decreasing_image':falling.public(),
            'difference_image':grid|{'image':observed.tolist(),'support':both.tolist(),'unit':'Calibrated moment-rate equivalent per mm'},
            'common_direction_only':grid|{'image':(only_up.astype(int)-only_down.astype(int)).tolist(),
                            'support':(rising.mask|falling.mask).tolist(),'unit':'direction support flag'}}
