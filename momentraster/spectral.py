"""Joint interpretation of actual independent induction frequencies with blind receiver traces."""

from dataclasses import dataclass

import numpy as np

from .inventory import FitOptions, Recovery, compile_band, invert
from .reference import calibrate
from .tracking import Geometry
from .units import Invalid, key, real


@dataclass(frozen=True)
class SpectralPlan:
    fits: tuple[int,...]
    witnesses: tuple[int,...]
    tolerance: float
    physical_distances: tuple

    @classmethod
    def arrange(cls,native,requested=None,tolerance=5.):
        if len(native.drives)<3 or not any(band.hold for band in native.drives):
            raise Invalid('Spectral reconstruction needs two actually fitted frequencies and a separately recorded held frequency.')
        use=tuple(i for i,one in enumerate(native.drives) if not one.hold)
        if requested is not None:
            if not isinstance(requested,list) or not 2<=len(requested)<=8:
                raise Invalid('Pick at least two actual fitting frequencies to reconstruct one common material plane.')
            selected=tuple(dict.fromkeys(native.band(key(item,'Requested physical frequency'))[0] for item in requested))
            if not set(selected)<=set(use):
                raise Invalid('The independently held measured frequency cannot be used to fit any pixel.')
            use=tuple(sorted(selected))
        witnesses=tuple(i for i,one in enumerate(native.drives) if one.hold)
        u=[native.drives[i].hz for i in use]
        if len(u)<2 or u[-1]/u[0]<1.3:
            raise Invalid('Mutually supporting frequency observations need a physical frequency span of at least 1.3.')
        return cls(use,witnesses,real(tolerance,'Maximum held observations normalized residual',1.2,20.),tuple(u))

    def public(self,native):
        return {'used_for_fitted_material_mass':[native.drives[i].public() for i in self.fits],
                'independently_withheld_frequencies':[native.drives[i].public() for i in self.witnesses],
                'actual_ratio_between_extreme_used_frequencies':self.physical_distances[-1]/self.physical_distances[0],
                'minimum_actual_frequency_step_hz':float(np.min(np.diff(self.physical_distances))),
                'independent_sigma_limit':self.tolerance}


def _energy_by_material(matrix,size,count):
    physical=[]
    norms=[]
    for j in range(count):
        sample=matrix[:,j*size:(j+1)*size]
        raw=float(np.linalg.norm(sample))
        norms.append(max(raw,1e-12))
        physical.append(sample.reshape(-1))
    gram=np.asarray([[np.dot(a,b)/(m*n) for b,n in zip(physical,norms)] for a,m in zip(physical,norms)])
    return {'per_material_noise_scaled_forward_energy':norms,'weighted_per_material_operator_correlation':gram.tolist()}


def _predict_blind(model,vector,limit):
    available=model.training+model.held
    checks=[item.diagnostics(vector) for item in available]
    start=np.concatenate([row.forecast(vector)-row.values_uv for row in available])
    real_rms=float(np.sqrt(np.mean(start**2)))
    scaled=np.concatenate([(row.forecast(vector)-row.values_uv)/row.raw_noise_uv for row in available])
    summary={'physical_band':model.archive.drives[model.band].public(),'independent_readings':checks,
             'native_data_excluded_from_fit':True,'real_RMS_µV':real_rms,
             'noise_scaled_RMS':float(np.sqrt(np.mean(scaled**2))),
             'true_physical_receiver_rows':sum(row.selected_count for row in available),'calibration_standards':model.independent_calibrations}
    summary['accepted']=bool(all(row['actual_noise_scaled_RMS']<=limit for row in checks))
    return summary


def solve_spectral(native,raw=None,requested=None):
    fit=FitOptions.read(raw)
    prescription=SpectralPlan.arrange(native,requested,fit.holdout_limit)
    if len(prescription.fits)+len(prescription.witnesses)>6:
        raise Invalid('Run the same fit with up to six physical frequency originals at a time.')
    canvas=fit.grid(Geometry(native,prescription.fits[0]))
    measured=[]
    for ix in prescription.fits:
        measured.append(compile_band(native,ix,fit,grid=canvas))
    if len({tuple(item.id for item in scan.materials) for scan in measured})!=1:
        raise Invalid('The different physical frequency inverses need consistent measured material references.')
    matrices=[]
    tracks=[]
    energies=[]
    for model in measured:
        a,b=model.design
        matrices.append(a)
        tracks.append(b)
        energies.append({'actual_hz':native.drives[model.band].hz}|_energy_by_material(a,canvas.size,len(model.materials)))
    if sum(x.size for x in matrices)>31_000_000:
        raise Invalid('Shrink the grid or physically sampled coil set for this joint frequency inversion.')
    normal=np.vstack(matrices)
    observations=np.concatenate(tracks)
    state=invert(normal,observations,canvas,len(measured[0].materials),fit)
    hold=[]
    for item in prescription.witnesses:
        view=compile_band(native,item,fit,grid=canvas)
        hold.append(_predict_blind(view,state.values,fit.holdout_limit))
    decision='independent material frequency passes' if all(one['accepted'] for one in hold) else 'independent physical frequency disagrees'
    return Recovery(state,measured[0].materials,canvas,tuple(measured),{
        'model':'Common nonnegative material image fit to actual multi-frequency induction traces',
        'source_archive':native.id,'physical_frequency_plan':prescription.public(native),
        'fit_operator_conditioning':energies,'fully_independent_frequency_checks':hold,'qualification':decision,
        'settings':fit.public(),'band_authority':'Only separate material standards, not specimen traces, may enter receiver characterization at the held frequencies.',
    })


def frequency_transfer(native,standard):
    selected=native.tracers[standard]
    lines=[]
    for i,scope in enumerate(native.drives):
        result=calibrate(native,i,standard)
        report=result.public(True)
        harmonic=report['held_harmonic_measurements']['measured_with_electronic_phase_removed']
        evidence=[]
        for row in harmonic['phasors']:
            ratio=row['magnitude']/max(selected.mass_mg,1e-10)
            evidence.append({'physical_harmonic':row['harmonic'],'actual_hz':row['actual_hz'],
                             'microvolts_per_mg':ratio,'signed_phase_deg':row['signed_phase_deg'],
                             'verified_physical_IQ_per_mg':[v/selected.mass_mg for v in row['physical_value_iq']]})
        lines.append({'physical_drive':scope.public(),'actual_relaxation_us':result.learned.tau_us,
                      'thermal_c':selected.temperature_C,'qualifies_with_other_sweep':result.accepted,
                      'samples':evidence,'captured_reference_harmonics':harmonic['fit_support_count']})
    return {'principle':'Receiver response per physically measured mass at distinct independent original frequencies.',
            'material':selected.public(),'measured_frequency_transfer':lines}
