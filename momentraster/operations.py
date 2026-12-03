"""Public operations of the instrument workbench and their required measured inputs."""

from dataclasses import dataclass

from . import VERSION
from .archive import encode_json
from .coil_check import independent_noise, receiver_agreement
from .bandlimit import analyze_wave_stopband, compare_stopband
from .confidence import propagation
from .desmear import compensated_xspace, time_recovery_report
from .inventory import reconstruct
from .field_profile import compare_actual_tracks, map_field
from .library import token
from .receive import Receive, actual_harmonics, saturation_inventory
from .prediction import held_residual_image, predict_native
from .relaxometry import compare_harmonic_order, harmonic_relaxation
from .reference import independent_reference_sweep, material_report
from .resolution import observed_site_correlation,resolution_image,trajectory_coverage
from .return_check import review_return
from .seat_ledger import build_seat_ledger
from .spatial_mass import high_mass_regions, inspect_section, region_mass
from .spectral import frequency_transfer, solve_spectral
from .tracking import Geometry, reconcile_landmarks
from .source_quality import support_view, common_coil_periods
from .site_alignment import translation_diagnostic
from .standard_transfer import combined_reference, transferred_reference
from .timing_check import timing_report, audit_rows
from .units import Invalid, choice, integer, setting_fields
from .witness import independent_camera_affine, inspect_camera
from .xspace import direction_comparison, xspace_report


@dataclass(frozen=True)
class View:
    id: str
    label: str
    description: str
    controls: tuple
    independent_second: bool = False
    primary_layer: str | None = None

    def public(self):
        return {'id':self.id,'label':self.label,'purpose':self.description,'controls':list(self.controls),
                'independent_return':self.independent_second,'selected_layer':self.primary_layer}


CORE=(
    View('raw','Native induction','Inspect the untouched signed pickup raster, actual receiver times and caps.',
         ('band','sweep','row','coil'),False,'native_raster'),
    View('track','Field-free track','Find where the independently measured magnetic zero crossed each physical row.',
         ('band','sweep','row'),False,'track_velocity_image'),
    View('harmonics','Coil harmonics','Measure actual time-based harmonic amplitude, signed phase and independent held projection.',
         ('band','sweep','row','coil','through')),
    View('blank','Blank subtraction','Account for real unloaded fixture induction and independently calibrate receiver noise.',
         ('band','sweep','row','coil'),False,'blank_corrected_raster'),
    View('reference','Material calibration','Estimate actual material saturation width and relaxation from independent calibrated reference pellets.',
         ('band','material')),
    View('xspace','Direct moment image','Grid physical positions with measured, signed velocity-normalized induction.',
         ('band','gridding'),False,'image'),
    View('relaxation','Relaxation recovery','Restore a physically bounded causal response supported by the independent material calibration.',
         ('band','material','gridding','through','inverse_cap'),False,'image'),
    View('mass','Quantitative mass','Resolve a nonnegative sheet map with actual waveform and independent holdout evidence.',
         ('band','fit','metrology','field_seat'),False,'total_mass_image'),
    View('multi-band','Frequency separation','Fit one common material image across real frequency drives and predict an untouched specimen frequency.',
         ('fit','fitted_bands'),False,'total_mass_image'),
    View('return','Independent return','Reconstruct each visit from its own sources and compare unseen cross-site response.',
         ('band','fit','return_scope'),True,'difference'),
)
ADDITIONAL=(
    View('directions','Sweep agreement','Compare physically opposite travel through the same observed positions.',
         ('band','gridding'),False,'difference_image'),
    View('resolution','Point spread','Measure the physically observed local spread, sensitivity and material leakage around a site.',
         ('band','material','point_mm','fit'),False,'actual_focus_response_image'),
    View('coverage','Spatial coverage','Map which field-free tracks observed the physical plane.',
         ('band','fit'),False,'physically_recorded_direction_count_image'),
    View('camera','Survey image','Read absolute positions from the separately recorded marker images.',
         ('frame','point_radius'),False,'actual_camera_frame'),
    View('coil-comparison','Receiver comparison','Inspect matched native coil phasors and separate blank noise covariance.',
         ('band','sweep','row','through')),
    View('local-condition','Known site conditioning','Read noise-limited independence and interference across physically supported sites.',
         ('band','sites','fit')),
    View('raw-recovery','Corrected waveform','Compare raw and bounded temporal model at one actual independent source line.',
         ('band','sweep','row','coil','material','through','inverse_cap')),
    View('frequency-reference','Reference field response','Read physically measured harmonic responses at all original frequencies.',
         ('material',)),
    View('survey','Independent field survey','Measure the physical field-plane witness offsets and validated affine geometry.',
         ()),
    View('timing','Physical clock check','Compare actual native timing, field-zero crossings and held harmonic phase.',
         ('band','sweep','row','phase_limit_deg')),
    View('support','Acquisition support','Separate true coil saturation, missing receiver data and unavailable physical field positions.',
         ('band','sweep','coil','minimum'),False,'layer'),
    View('field','Selection field','Read the surveyed selection field at one actually observed position and time.',
         ('band','sweep','row','sample'),False,'available_both_axes_magnitude'),
    View('tracked-return','Field calibration return','Compare actual matched Hall positions on independent physical visits.',
         ('band','sweep','maximum'),True,'shared_phase_difference_plot'),
    View('mass-confidence','Mass uncertainty','Propagate measured blank noise through the actual regularized two-material operator.',
         ('band','fit','polygon_mm','probability','uncertainty_mode')),
    View('held-residuals','Held residual image','Map residuals of independent actual pickup samples back to supported physical sites.',
         ('band','fit','minimum'),False,'held_raw_waveform_RMS_per_cell_std'),
    View('forward','Known material forecast','Test a declared physical load against an actual receiver coil and trajectory.',
         ('band','sweep','coil','placements'),False,'actual_pickup_error'),
    View('reference-joint','Common material standard','Fit independent references jointly and test an actually unused frequency.',
         ('material','maximum')),
    View('reference-return','Independent standard transfer','Compare exact material calibration on a true second coil and field survey.',
         ('band','material','maximum'),True),
    View('relaxation-harmonics','Independent phase relaxation','Estimate material relaxation from observed harmonic phase with independent physical holdout.',
         ('band','material','through','harmonic_windows')),
    View('motion','Material translation diagnostic','Compare a suggested physical displacement to separate true held pickup data.',
         ('band','fit','maximum'),True,'registered_candidate_plane'),
    View('stopband','Receiver bandwidth check','Read physically retained waveform and material sensitivity after removing unavailable harmonics.',
         ('band','sweep','coil','row','fit','upper'),False,'retained_subspace_relative_image'),
)
ALL={one.id:one for one in CORE+ADDITIONAL}


def tool_catalog():
    return {'core':[one.public() for one in CORE],'additional':[one.public() for one in ADDITIONAL]}


@dataclass(frozen=True)
class Command:
    operation: View
    primary: str
    secondary: str | None
    settings: dict

    @classmethod
    def read(cls,parts):
        doc=setting_fields(parts,('operation','primary','secondary','settings','version'),'Instrument request')
        selected=choice(doc.get('operation'),'Physical measurement operation',tuple(ALL))
        tool=ALL[selected]
        settings=setting_fields(doc.get('settings',{}),tool.controls,tool.label+' settings')
        receiver=doc.get('secondary')
        second=token(receiver,'original') if receiver is not None and receiver!='' else None
        if tool.independent_second and second is None:
            raise Invalid('Choose the independent return acquisition.')
        if not tool.independent_second and second is not None:
            raise Invalid('This physical measurement uses one retained original acquisition.')
        if len(encode_json(settings))>18_000:
            raise Invalid('Use a bounded set of physical instrument settings.')
        return cls(tool,token(doc.get('primary'),'original'),second,settings)

    def public(self):
        return {'operation':self.operation.id,'primary':self.primary,'secondary':self.secondary,
                'settings':self.settings,'version':VERSION}


def assign(native,raw):
    band=native.band(raw.get('band'))[0]
    sweep=native.sweep(raw.get('sweep'))[0]
    coil=native.receiver(raw.get('coil'))[0]
    row=integer(raw.get('row',native.nrows//2),'Actual survey row',0,native.nrows-1)
    return band,sweep,row,coil


def _raw(native,settings,unused,repository=None):
    band,sweep,row,coil=assign(native,settings)
    capture=Receive(native,band)
    lines=capture.line(sweep,row,coil)
    return {'source_line':lines.public(),'native_raster':capture.plane(sweep,coil),
            'actual_peak_and_support_bounds':saturation_inventory(native,band),
            'actual_survey_row_y_mm':float(native.parts['row_station_mm'][row]),
            'active_frequency':native.drives[band].public()}


def _track(native,settings,unused,repository=None):
    band,sweep,row,_=assign(native,settings)
    geometry=Geometry(native,band)
    actual=geometry.sweep(sweep)
    return actual.public(native,band,sweep)|{'selected_physical_line':actual.tracks[row].public(),
            'hall_reference':native.hall.public(),
            'track_velocity_image':{'values':actual.velocity[:,:,0].tolist(),'support':actual.covered.tolist(),
                                   'row_station_mm':native.parts['row_station_mm'].tolist(),'unit':'mm/s'}}


def _harmonics(native,settings,unused,repository=None):
    f,d,r,c=assign(native,settings)
    return actual_harmonics(native,f,d,r,c,settings.get('through',9))


def _blank(native,options,unused,repository=None):
    f,d,r,c=assign(native,options)
    receiver=Receive(native,f)
    return {'selected_native_blank':receiver.line(d,r,c).public(),
            'blank_corrected_raster':receiver.plane(d,c,'background corrected'),
            'physical_noise_statistics':independent_noise(native,f,d).public([one.id for one in native.receivers]),
            'all_physically_held_receivers':receiver.blank_device()}


def _reference(native,options,unused,repository=None):
    band=native.band(options.get('band'))[0]
    material=native.material(options.get('material'))[0]
    return material_report(native,band,material)


def _xspace(native,options,unused,repository=None):
    return xspace_report(native,native.band(options.get('band'))[0],options.get('gridding'))


def _relax(native,options,unused,repository=None):
    f=native.band(options.get('band'))[0]
    return compensated_xspace(native,f,options.get('material'),options.get('gridding'),
                              options.get('through',13),options.get('inverse_cap',4.5))


def _mass(native,options,unused,repository=None):
    f=native.band(options.get('band'))[0]
    core=reconstruct(native,f,options.get('fit'))
    bar=core.public()
    if 'metrology' in options:
        chosen=setting_fields(options['metrology'],('polygon_mm','section_mm','connected_regions'),'Physical image quantification')
        if 'polygon_mm' in chosen:
            bar['actual_physical_region_mass']=region_mass(core,chosen['polygon_mm'])
        if 'section_mm' in chosen:
            path=chosen['section_mm']
            if not isinstance(path,list) or len(path)!=2:
                raise Invalid('Choose two actual endpoints in mm for the mass section.')
            bar['actual_physical_section']=inspect_section(core,*path)
        if 'connected_regions' in chosen:
            controls=setting_fields(chosen['connected_regions'],('minimum_mg','minimum_area_mm2','minimum_sites'),'Connected specimen regions')
            bar['physical_connected_regions']=high_mass_regions(core,**controls)
    if 'field_seat' in options:
        bar['actual_physical_seat_ledger']=build_seat_ledger(repository,native,options)
    return bar


def _multiband(native,options,unused,repository=None):
    return solve_spectral(native,options.get('fit'),options.get('fitted_bands')).public()


def _return(native,options,other,repository=None):
    return review_return(native,other,native.band(options.get('band'))[0],options.get('fit'),options.get('return_scope'))


def _direction(native,options,unused,repository=None):
    return direction_comparison(native,native.band(options.get('band'))[0],options.get('gridding'))


def _res(native,options,unused,repository=None):
    return resolution_image(native,native.band(options.get('band'))[0],options.get('point_mm',[0.,0.]),
                            options.get('material'),options.get('fit'))


def _cover(native,options,unused,repository=None):
    return trajectory_coverage(native,native.band(options.get('band'))[0],options.get('fit'))


def _photo(native,options,unused,repository=None):
    return inspect_camera(native,options.get('frame',0),options.get('point_radius',1.4))


def _coil(native,options,unused,repository=None):
    f,d,r,c=assign(native,options)
    return receiver_agreement(native,f,d,r,options.get('through',9))


def _condition(native,options,unused,repository=None):
    return observed_site_correlation(native,native.band(options.get('band'))[0],options.get('sites'),options.get('fit'))


def _time(native,options,unused,repository=None):
    f,d,r,c=assign(native,options)
    return time_recovery_report(native,f,d,r,c,native.material(options.get('material'))[0],options.get('through',13),options.get('inverse_cap',4.5))


def _frequency(native,options,unused,repository=None):
    material=native.material(options.get('material'))[0]
    return frequency_transfer(native,material)|independent_reference_sweep(native,material)


def _survey(native,options,unused,repository=None):
    return reconcile_landmarks(native)|{'actual_camera_check':independent_camera_affine(native)}


def _timing(native,options,unused,repository=None):
    band,sweep,row,_=assign(native,options)
    return timing_report(native,band,sweep,row,options.get('phase_limit_deg',2.9))|{'physical_rows':audit_rows(native,band,sweep)}


def _support(native,options,unused,repository=None):
    band,sweep,_,coil=assign(native,options)
    return support_view(native,band,sweep,coil,options.get('minimum',4))|common_coil_periods(native,band,sweep)


def _field(native,options,unused,repository=None):
    f,d,r,_=assign(native,options)
    return map_field(native,f,d,r,options.get('sample',native.native_points//2))


def _track_return(native,options,received,repository=None):
    f,d,_,_=assign(native,options)
    return compare_actual_tracks(native,received,f,d,options.get('maximum',.15))


def _uncertainty(native,options,unused,repository=None):
    f=native.band(options.get('band'))[0]
    return propagation(native,f,options.get('fit'),options.get('polygon_mm'),
                       options.get('probability',.95),options.get('uncertainty_mode','all observable cells'))


def _spatial_residual(native,options,unused,repository=None):
    f=native.band(options.get('band'))[0]
    return held_residual_image(native,f,options.get('fit'),options.get('minimum',3))


def _known_forward(native,options,unused,repository=None):
    f,d,_,c=assign(native,options)
    return predict_native(native,f,d,c,options.get('placements'))


def _same_reference(native,options,unused,repository=None):
    chosen=native.material(options.get('material'))[0]
    return combined_reference(native,chosen,options.get('maximum',3.5)).public()


def _material_return(native,options,received,repository=None):
    f=native.band(options.get('band'))[0]
    chosen=native.material(options.get('material'))[0]
    return transferred_reference(native,received,f,chosen,options.get('maximum',3.7))


def _phase_material(native,options,unused,repository=None):
    f=native.band(options.get('band'))[0]
    chosen=native.material(options.get('material'))[0]
    observed=harmonic_relaxation(native,f,chosen,options.get('through',11))
    windows=options.get('harmonic_windows')
    if windows is not None:
        observed['independently_compared_wave_windows']=compare_harmonic_order(native,f,chosen,windows)
    return observed


def _motion(native,options,received,repository=None):
    f=native.band(options.get('band'))[0]
    return translation_diagnostic(native,received,f,options.get('fit'),options.get('maximum',1.8))


def _stopband(native,options,unused,repository=None):
    f,d,r,c=assign(native,options)
    count=integer(options.get('upper',1),'Excluded low harmonic count',1,4)
    return compare_stopband(native,f,options.get('fit'),count)|{
        'selected_raw_waveform_comparison':analyze_wave_stopband(native,f,d,r,c,list(range(1,count+1)))}


DISPATCH={'raw':_raw,'track':_track,'harmonics':_harmonics,'blank':_blank,'reference':_reference,'xspace':_xspace,
          'relaxation':_relax,'mass':_mass,'multi-band':_multiband,'return':_return,'directions':_direction,'resolution':_res,
          'coverage':_cover,'camera':_photo,'coil-comparison':_coil,'local-condition':_condition,
          'raw-recovery':_time,'frequency-reference':_frequency,'survey':_survey,
          'timing':_timing,'support':_support,'field':_field,'tracked-return':_track_return,
          'mass-confidence':_uncertainty,'held-residuals':_spatial_residual,'forward':_known_forward,
          'reference-joint':_same_reference,'reference-return':_material_return,
          'relaxation-harmonics':_phase_material,'stopband':_stopband,'motion':_motion}


def execute(repository,submitted):
    request=Command.read(submitted)
    current=repository.open_original(request.primary)
    secondary=None if request.secondary is None else repository.open_original(request.secondary)
    details=DISPATCH[request.operation.id](current,request.settings,secondary,repository)
    basic={'operation':request.operation.public(),
           'originals':[{'identity':x.id,'source_sha256':x.content,'real_visit':x.visit,'physical_datum':x.datum,'source_kind':x.native_kind}
                        for x in (current,secondary) if x is not None]}
    return repository.computed(request.public(),details|basic)
