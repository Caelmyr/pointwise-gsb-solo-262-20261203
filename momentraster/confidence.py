"""Local uncertainty in the magnetic mass plane at independently observed noise levels."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import ndtri

from .inventory import FitOptions, Recovery, compile_band, invert, space_penalty
from .resolution import scalars
from .spatial_mass import Bounds
from .units import Invalid, real


@dataclass(frozen=True)
class LinearConfidence:
    normal: np.ndarray
    measurement: np.ndarray
    factor: tuple
    regularization: float
    valid: np.ndarray
    noise_scale: float
    solid_characteristic: float

    def map_std(self):
        covariance=cho_solve(self.factor,self.measurement,check_finite=False)
        functional=cho_solve(self.factor,covariance.T,check_finite=False).T
        diagonal=np.maximum(np.diag(functional),0.)
        return np.sqrt(diagonal)*self.noise_scale

    def contrast(self,pattern):
        relevant=pattern[self.valid]
        direction=cho_solve(self.factor,relevant,check_finite=False)
        sigma2=direction@(self.measurement@direction)*self.noise_scale**2
        gain=float(np.dot(direction,relevant))
        return float(np.sqrt(max(sigma2,0.))),gain


def _safe_covariance(normal,relative_weight):
    n=normal.shape[0]
    out=normal.copy()
    diag=np.diag(normal)
    median=max(float(np.median(diag)),1e-15)
    out.flat[::n+1]+=max(relative_weight*median,1e-10)
    return out


def confidence(recipe,map_,full_design,regularization,excess,boundary):
    cut=map_.computed.coefficients_supported.copy()
    if boundary=='positive material only':
        cut &= map_.computed.values>1e-7
    index=np.flatnonzero(cut)
    if not len(index) or len(index)>900:
        raise Invalid('The requested uncertainty calculation has too few or too many physically supported coefficients.')
    actual=full_design[:,index]
    G=actual.T@actual
    initial=float(np.percentile(np.sqrt(np.diag(G)),85))
    prior=space_penalty(recipe.grid,len(recipe.materials))[:,index]
    regular=regularization*initial**2
    B=_safe_covariance(G+(prior.T@prior).toarray()*regular,2e-7)
    use=cho_factor(B,check_finite=False)
    return LinearConfidence(B,G,use,regular,cut,excess,initial)


def _all_truth(map_,model):
    held=[]
    for record in model.held:
        detail=record.diagnostics(map_.computed.values)
        held.append(detail['actual_noise_scaled_RMS'])
    if not held:
        raise Invalid('Independent captured holdout is needed to scale the physical image noise.')
    data=max(1.,float(np.sqrt(np.mean(np.square(held)))))
    return held,data


def _cross_material_fisher(white,grid,materials,threshold=1e-4):
    masks=[]
    singular=[]
    for i in range(materials):
        point=i*grid.size
        target=white[:,point:point+grid.size]
        operator,scale,_=np.linalg.svd(target,full_matrices=False)
        use=scale>=max(threshold*scale[0],1e-10)
        singular.append(scale[use].tolist())
        masks.append(operator[:,use])
    compare=[]
    for i,a in enumerate(masks):
        for j,b in enumerate(masks[:i]):
            gamma=np.linalg.svd(a.T@b,compute_uv=False)
            compare.append({'measurement_layer_pair':[j,i],'maximum_canonical_corr':float(gamma.max()) if len(gamma) else None,
                            'physically_nearly_overlapping_modes':int((gamma>.995).sum()),
                            'shared_singular_values':gamma.tolist()[:16]})
    return {'qualified_singular_modes_per_material':[len(one) for one in singular],
            'smallest_physically_supported_singular_modes':[row[-1] if row else None for row in singular],
            'strongest_physically_observed_singular_modes':[row[0] if row else None for row in singular],
            'dominant_material_design_overlap':compare,'measured_pass_count':len(white)}


def _chart(result,standard,probability):
    map_std=np.zeros(result.computed.values.shape)
    map_std[standard.valid]=standard.map_std()
    spread=map_std.reshape(result.maps.shape)
    active=standard.valid.reshape(result.masks.shape)
    center=ndtri((1+probability)/2)
    fields={}
    for i,info in enumerate(result.kinds):
        view=result.maps[i]
        current=spread[i]
        support=active[i]
        fields[info.id+'_one_sigma_mg']=scalars(result.grid,current,support,'physical 1σ magnetic mass in mg')
        fields[info.id+'_lower_bound_mg']=scalars(result.grid,np.maximum(view-center*current,0.),support,'conditional lower mass bound in mg')
        fields[info.id+'_upper_bound_mg']=scalars(result.grid,view+center*current,support,'conditional upper mass bound in mg')
    per_material=[{'id':one.id,'mean_local_sigma_mg':float(np.mean(spread[i][active[i]])) if active[i].any() else None,
                   'maximum_local_sigma_mg':float(np.max(spread[i][active[i]])) if active[i].any() else None,
                   'current_supported_cell_count':int(active[i].sum())}
                 for i,one in enumerate(result.kinds)]
    return {'images':fields,'image_sigma_statistics':per_material,'linear_confidence_scale':float(center)}


def _region(recovery,standard,polygon,probability):
    count=recovery.grid.size
    actual_grid=recovery.grid
    amplitude=ndtri((1+probability)/2)
    objects=[]
    shared=np.zeros(len(standard.valid))
    for i,material in enumerate(recovery.kinds):
        active=standard.valid[i*count:(i+1)*count]
        measured=Bounds.make(actual_grid,active,polygon)
        select=(measured.weight*measured.valid/actual_grid.cell_mm2).reshape(-1)
        field=np.zeros(len(standard.valid))
        field[i*count:(i+1)*count]=select
        if not select.any():
            objects.append({'material_id':material.id,'status':'outside this coefficient support'})
            continue
        mag=float(field@recovery.computed.values)
        dev,gain=standard.contrast(field)
        shared+=field
        objects.append({'material_id':material.id,'actual_weighted_mass_mg':mag,'conditional_sigma_mg':dev,
                        'inversion_influence_mg2':gain,'physical_area_record':measured.public(),
                        'reported_conditional_interval_mg':[max(0.,mag-amplitude*dev),mag+amplitude*dev]})
    total=shared@recovery.computed.values
    dev,gain=standard.contrast(shared)
    return {'per_material':objects,'sum_shared_mass_mg':float(total),'summed_mass_with_joint_cross_material_correlation_sigma_mg':dev,
            'summed_mass_conditional_interval_mg':[max(0.,float(total-amplitude*dev)),float(total+amplitude*dev)]}


def propagation(native,band,raw=None,polygon=None,probability=.95,mode='all observable cells'):
    if mode not in ('all observable cells','positive material only'):
        raise Invalid('Use all observable image coefficients or the current positive-material mask.')
    level=real(probability,'Central uncertainty probability',.50,.999)
    settings=FitOptions.read(raw)
    capture=compile_band(native,band,settings)
    white,y=capture.design
    result=invert(white,y,capture.grid,len(capture.materials),settings)
    found=Recovery(result,capture.materials,capture.grid,(capture,),{})
    old,physical_factor=_all_truth(found,capture)
    sigma=confidence(capture,found,white,max(settings.smoothing,3e-8),physical_factor,mode)
    extras={'actual_band':native.drives[band].public(),'reconstruction_settings':settings.public(),
            'physical_uncertainty_probability':level,'calculated_stability_support_mode':mode,
            'actual_raw_holdout_sigma':old,'residual_uncertainty_multiplier':physical_factor,
            'physical_operator_reference_norm':sigma.solid_characteristic,
            'local_linear_model':'Measured blank-noise covariance and linearized regularized mass model. Values do not imply exact posterior probability.',
            'source_material_coherence':_cross_material_fisher(white,capture.grid,len(capture.materials))}
    if polygon is not None:
        extras['independent_mask_mass_uncertainty']=_region(found,sigma,polygon,level)
    return extras|_chart(found,sigma,level)
