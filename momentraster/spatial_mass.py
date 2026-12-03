"""Measure mass, area, local trace and retained regions on a supported physical raster."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from .units import Invalid, integer, real


def _polygon(points):
    if not isinstance(points,list) or not 3<=len(points)<=30:
        raise Invalid('An image measurement area needs three to thirty actual boundary points.')
    if any(not isinstance(row,list) or len(row)!=2 for row in points):
        raise Invalid('A physical region needs x and y in mm at each polygon vertex.')
    physical=np.stack([np.asarray([real(v,'Actual region coordinate',-1e5,1e5) for v in row]) for row in points])
    if len(np.unique(physical,axis=0))!=len(physical):
        raise Invalid('Use one set of distinct physical boundary coordinates.')
    return physical


def _cross(left,right):
    return left[...,0]*right[...,1]-left[...,1]*right[...,0]


def _area(corners):
    return np.dot(corners[:,0],np.roll(corners[:,1],-1))/2-np.dot(corners[:,1],np.roll(corners[:,0],-1))/2


def _convex(points):
    shape=_polygon(points)
    if _area(shape)<0:
        shape=shape[::-1]
    for begin,end in zip(shape,np.roll(shape,-1,axis=0)):
        if (_cross(end-begin,shape-begin)<-1e-9).any():
            raise Invalid('Area measurement requires an ordered convex physical polygon.')
    if _area(shape)<=1e-8:
        raise Invalid('A surveyed area boundary must enclose a physical area.')
    return shape


def _clip(subject,origin,end):
    order=end-origin
    result=[]
    if not len(subject):
        return np.zeros((0,2))
    old=subject[-1]
    sign=_cross(order,old-origin)
    for new in subject:
        target=_cross(order,new-origin)
        if sign*target<0:
            result.append(old+(new-old)*sign/(sign-target))
        if target>=0:
            result.append(new)
        old,sign=new,target
    return np.asarray(result).reshape(-1,2)


def _covered_rect(point,step,outline):
    half=step/2
    rectangle=point+np.asarray([[-half[0],-half[1]],[half[0],-half[1]],[half[0],half[1]],[-half[0],half[1]]])
    for origin,end in zip(outline,np.roll(outline,-1,axis=0)):
        rectangle=_clip(rectangle,origin,end)
        if len(rectangle)<3:
            return 0.
    return _area(rectangle)


@dataclass(frozen=True)
class Bounds:
    weight: np.ndarray
    valid: np.ndarray
    outline: np.ndarray

    @classmethod
    def make(cls,grid,candidates,polygon):
        shape=_convex(polygon)
        extent=np.asarray([grid.x[1]-grid.x[0],grid.y[1]-grid.y[0]])
        lower,upper=shape.min(axis=0)-extent/2,shape.max(axis=0)+extent/2
        where=((grid.positions>=lower)&(grid.positions<=upper)).all(axis=1)
        area=np.zeros(grid.size)
        for ix in np.flatnonzero(where):
            area[ix]=_covered_rect(grid.positions[ix],extent,shape)
        physical_mask=np.asarray(candidates).ravel()
        return cls(area.reshape(grid.shape),(area>1e-10).reshape(grid.shape)&physical_mask.reshape(grid.shape),shape)

    @property
    def physical_area(self):
        return _area(self.outline)

    def public(self):
        covered=self.weight[self.valid].sum()
        return {'declared_area_mm2':float(self.physical_area),'intersects_raster_measured_area_mm2':float(self.weight.sum()),
                'accepted_physical_area_mm2':float(covered),'supported_image_fraction':float(min(covered/self.physical_area,1.)),
                'actual_masked_intersection_mm2':float(self.weight[~self.valid].sum()),
                'contributing_cells':int(self.valid.sum()),'actual_polygon_mm':self.outline.tolist()}


def _physical_quantities(grid,material,shape,limit):
    if not shape.valid.any():
        return {'status':'no supported particle image in this region'}|shape.public()
    fraction=shape.weight[shape.valid]/grid.cell_mm2
    local=material[shape.valid]
    weighted=fraction*local
    weighted_area=shape.weight[shape.valid]
    physical_mass=float(weighted.sum())
    density=physical_mass/weighted_area.sum()
    center=np.stack(np.meshgrid(grid.x,grid.y),axis=-1)[shape.valid]
    candidate=np.where(fraction>limit)[0]
    details={'status':'measured' if shape.public()['supported_image_fraction']>=.995 else 'partially measured',
             'adopted_particle_mass_mg':physical_mass,'weighted_density_mg_per_mm2':float(density),
             'weighted_image_peak_mg_per_cell':float(local.max()),
             'maximum_qualified_cell_mass_mg':float(local[candidate].max()) if len(candidate) else None,
             'aperture_weighted_centroid_mm':np.average(center,weights=weighted,axis=0).tolist() if physical_mass>1e-14 else None}
    return shape.public()|details


def region_mass(recovered,raw_polygon,threshold=.60):
    required=real(threshold,'Minimum physical cell fraction for a peak',.0,1.)
    grid=recovered.grid
    per_material=[]
    combined=np.zeros(grid.shape)
    supported=recovered.masks.any(axis=0)
    for info,image,valid in zip(recovered.kinds,recovered.maps,recovered.masks):
        zone=Bounds.make(grid,valid,raw_polygon)
        quantified=_physical_quantities(grid,image,zone,required)
        per_material.append({'material_reference':info.public()}|quantified)
        combined+=np.where(valid,image,0.)
    whole=Bounds.make(grid,supported,raw_polygon)
    total=_physical_quantities(grid,combined,whole,required)
    return {'ordered_independent_material_quantities':per_material,'all_measurable_material':total,
            'combined_excluded_physical_cells':int(((whole.weight>0)&~whole.valid).sum()),
            'material_mass_is_integrated_with_fractional_survey_support':True}


def _tracks(grid,start,stop):
    width,height=grid.x[1]-grid.x[0],grid.y[1]-grid.y[0]
    boundaries=(np.r_[grid.x-width/2,grid.x[-1]+width/2],np.r_[grid.y-height/2,grid.y[-1]+height/2])
    delta=stop-start
    positions=[0.,1.]
    for axis,extent in enumerate(boundaries):
        if abs(delta[axis])<1e-12:
            continue
        found=(extent-start[axis])/delta[axis]
        positions.extend(found[(found>0)&(found<1)].tolist())
    positions=np.unique(np.asarray(positions))
    middle=(positions[:-1]+positions[1:])*.5
    coords=start+middle[:,None]*delta
    columns=np.searchsorted(boundaries[0],coords[:,0],side='right')-1
    rows=np.searchsorted(boundaries[1],coords[:,1],side='right')-1
    length=float(np.linalg.norm(delta))
    first,last=positions[:-1],positions[1:]
    return length,rows,columns,first,last


def inspect_section(recovered,from_xy,to_xy,selection='all'):
    def where(item):
        if not isinstance(item,list) or len(item)!=2:
            raise Invalid('A measured physical section requires two survey coordinates in mm.')
        return np.asarray([real(v,'Physical section coordinate',-1e5,1e5) for v in item])
    begin,end=where(from_xy),where(to_xy)
    grid=recovered.grid
    if np.linalg.norm(end-begin)<.025:
        raise Invalid('A spatial section needs a physical interval longer than 0.025 mm.')
    valid={v.id:i for i,v in enumerate(recovered.kinds)}
    if selection=='all':
        image=np.where(recovered.masks,recovered.maps,0).sum(axis=0)
        support=recovered.masks.any(axis=0)
    else:
        if selection not in valid:
            raise Invalid('Select a material returned from this same physical inversion.')
        selected=valid[selection]
        image=recovered.maps[selected]
        support=recovered.masks[selected]
    size,rows,cols,left,right=_tracks(grid,begin,end)
    observations=[]
    density_detected=0.
    measured_len=0.
    for y,x,a,b in zip(rows,cols,left,right):
        fitted=bool(0<=x<len(grid.x) and 0<=y<len(grid.y) and support[y,x])
        width=(b-a)*size
        density=float(image[y,x]/grid.cell_mm2) if fitted else None
        if fitted:
            density_detected+=density*width
            measured_len+=width
        observations.append({'distance_start_mm':float(a*size),'distance_end_mm':float(b*size),
                             'physical_start_xy_mm':(begin+a*(end-begin)).tolist(),'physical_stop_xy_mm':(begin+b*(end-begin)).tolist(),
                             'grid_index':[int(x),int(y)] if fitted else None,'density_mg_per_mm2':density,'actual_image_support':fitted})
    return {'material_selection':selection,'section_length_mm':size,'used_physical_length_mm':measured_len,
            'normalized_supported_length':measured_len/size,'supported_along_line_integral_mg_per_mm':density_detected,
            'original_cell_segments':observations}


def high_mass_regions(recovered,minimum_mg=.015,minimum_area_mm2=1.,minimum_sites=2):
    mass=real(minimum_mg,'Physical per-cell mass threshold in mg',1e-7,100.)
    area=real(minimum_area_mm2,'Physical connected region area in mm²',1e-6,1e5)
    pixels=integer(minimum_sites,'Minimum actual cell count',1,80)
    result=[]
    grid=recovered.grid
    xy=np.stack(np.meshgrid(grid.x,grid.y),axis=-1)
    for one,image,support in zip(recovered.kinds,recovered.maps,recovered.masks):
        connected,num=label((image>=mass)&support)
        bands=[]
        for i in range(1,num+1):
            region=connected==i
            size=grid.cell_mm2*region.sum()
            if region.sum()<pixels or size<area:
                continue
            needle=xy[region]
            value=image[region]
            band={'physical_region_index':i,'area_mm2':float(size),'supported_point_count':int(region.sum()),
                  'true_total_supported_mass_mg':float(value.sum()),'largest_cell_mass_mg':float(value.max()),
                  'support_centroid_mm':np.average(needle,axis=0,weights=value).tolist(),
                  'x_y_extent_mm':[needle.min(axis=0).tolist(),needle.max(axis=0).tolist()]}
            bands.append(band)
        result.append({'material_id':one.id,'retained_regions':bands,'all_connected_qualifying_area_mm2':sum(x['area_mm2'] for x in bands)})
    return {'materials':result,'physical_per_cell_limit_mg':mass,'minimum_physical_connected_area_mm2':area,
            'cell_count_minimum':pixels,'actual_grid_cell_area_mm2':grid.cell_mm2}
