"""Make independently seeded synthetic native captures for the inert workbench."""
import numpy as np

from momentraster.archive import Receiver, build
from momentraster.magnetics import Material, acquired_unit_signals


EXAMPLES={
    'bench-sheet':'Inert tag sheet · two magnetic components',
    'independent-return':'Second visit · separately measured tagged sheet',
    'displaced-puck':'Return visit · material moved to another seat',
    'shifted-field':'Second visit · measured scan-center displacement',
    'masked-edges':'Return visit · partly blocked field probe',
    'clock-change':'Return visit · receiver phase and pickup changes',
}
FREQUENCIES=np.asarray([1700.,3550.,6750.])
SWEEPS=3
P=192
FIELD_P=203
ROWS=np.linspace(-5.2,5.2,13)
BLANKS=7
G=np.asarray([[2.35,.04],[-.065,2.62]])
COUPLING=np.asarray([[1.,.031],[-.044,1.]])
STAGE=np.asarray([.047,-.055])
LSB=np.asarray([.00058,.00062])
OFFSET=np.array([200.,-90.])
ADC_LIMIT=32767

RECEIVERS=(
    {'id':'left-coil','uv_per_code':4.0,'adc_full_scale':ADC_LIMIT,'gain_v_per_moment_rate':6.6e-6,
     'delay_s':2.3e-6,'independent_noise_uv':42.,'coil_center_mm':[-1.2,.3],'coil_radius_mm':10.4},
    {'id':'right-coil','uv_per_code':4.3,'adc_full_scale':ADC_LIMIT,'gain_v_per_moment_rate':5.9e-6,
     'delay_s':3.54e-6,'independent_noise_uv':46.,'coil_center_mm':[2.13,-.8],'coil_radius_mm':10.1},
)
KNOWN=(
    {'id':'slow-stock','label':'Slow-dynamic reference pellet','mass_mg':.45,'saturation_mT':1.22,'prior_tau_us':53.,
     'axis_location_mm':[-.84,-.10],'temperature_c':23.8},
    {'id':'fast-stock','label':'Fast-dynamic reference pellet','mass_mg':.34,'saturation_mT':.97,'prior_tau_us':7.2,
     'axis_location_mm':[1.08,.27],'temperature_c':23.8},
)
MO=(
    Material('slow-stock',1.27,55.4,1.021),
    Material('fast-stock',.92,6.92,.983),
)


def _adc(values,step):
    return np.rint(values/step).clip(-ADC_LIMIT,ADC_LIMIT).astype(np.int16)


def _raster_locations(kind):
    a=np.asarray([[-2.25,ROWS[4]],[-.9,ROWS[4]],[-.9,ROWS[9]]])
    b=np.asarray([[2.7,ROWS[8]],[1.8,ROWS[9]],[.45,ROWS[7]]])
    if kind=='displaced-puck':
        a[1]+=np.array([1.35,ROWS[1]-ROWS[0]])
        b[0]+=np.array([-.9,ROWS[1]-ROWS[0]])
    return (a,b),(np.asarray([.29,.20,.18]),np.asarray([.21,.087,.062]))


def _route(cycle,row,sweep,phase,shift):
    turns=2*np.pi*cycle+phase
    preferred=np.asarray(row)[...,None]
    x=6.44*np.sin(turns)+.13*np.cos(2*turns-.34)+shift+.018*preferred
    y=np.ones(np.shape(turns))*preferred+.041*np.sin(2*turns+.14)+.020*np.sin(turns-.22)*preferred
    return np.stack((x,y),axis=-1)


def _background(period,sweep,coil,frequency):
    path=2*np.pi*period
    scale=frequency/3550.
    return (34.*(1+sweep)+7200.*scale*np.cos(path+.094*coil+.21*sweep)+820.*scale*np.sin(path-.10*coil)+
            390.*scale*np.cos(2*path-.36*coil)+150.*np.sin(3*path+.13*sweep)+17.*np.cos(4*path))


def independent_witness(rng):
    yy,xx=np.meshgrid(np.linspace(-6,6,68),np.linspace(-7,7,84),indexing='ij')
    points=np.stack(np.meshgrid(np.linspace(-4,4,4),np.linspace(-3,3,3)),axis=-1).reshape(-1,2)
    sigma=np.full_like(points,.021)
    record=points@np.asarray([[.999,.0012],[-.0007,1.001]])+np.asarray([.024,-.038])
    record+=rng.normal(0,.011,points.shape)
    raw=[]
    for a,b in record:
        blob=np.exp(-((xx-a)**2+(yy-b)**2)/.175)
        raw.append(np.rint(420+rng.normal(0,12,xx.shape)+3100.*blob).clip(0,65535).astype(np.uint16))
    cue=np.stack(raw)
    mask=np.ones(cue.shape,bool)
    mask[-1,-3:,-3:]=False
    return {'camera_adc':cue,'camera_support':mask,'frame_witness_s':np.linspace(17.,20.,len(cue)),
            'calibration_site_mm':points,'field_marks_mm':record,'field_marks_sigma_mm':sigma}


def archive(kind):
    number=list(EXAMPLES).index(kind)
    seed=136811+2659*number
    rng=np.random.default_rng(seed)
    native_static=np.asarray(ROWS)
    shift=.32 if kind=='shifted-field' else .0
    pathf=((0.,'increasing x','training'),(np.pi,'decreasing x','training'),(.64,'increasing x','held'))
    collect=[]
    for i,item in enumerate(RECEIVERS):
        message=dict(item)
        if kind=='clock-change':
            message['delay_s']+=1.9e-6+i*1.1e-6
            message['gain_v_per_moment_rate']*=.921 if i==0 else 1.078
        collect.append(message)
    receivers=tuple(Receiver.read(x) for x in collect)
    xyz,masses=_raster_locations(kind)
    native_shape=(len(FREQUENCIES),SWEEPS,len(ROWS),P,len(receivers))
    secondary=(len(FREQUENCIES),SWEEPS,len(ROWS),FIELD_P)
    blank=(len(FREQUENCIES),SWEEPS,BLANKS,P,len(receivers))
    reference=(len(FREQUENCIES),len(KNOWN),SWEEPS,P,len(receivers))
    data={'receiver_adc':np.zeros(native_shape,np.int16),'receiver_support':np.ones(native_shape,bool),
          'receiver_clock_s':np.zeros(native_shape[:-1]),'hall_adc':np.zeros((*secondary,2),np.int16),
          'hall_support':np.ones((*secondary,2),bool),'hall_clock_s':np.zeros(secondary),
          'blank_adc':np.zeros(blank,np.int16),'blank_support':np.ones(blank,bool),'blank_clock_s':np.zeros(blank[:-1]),
          'reference_adc':np.zeros(reference,np.int16),'reference_support':np.ones(reference,bool),
          'reference_clock_s':np.zeros(reference[:-1]),'row_station_mm':native_static}
    periods=np.arange(P)/P
    for band,f in enumerate(FREQUENCIES):
        for sweep,(phase,direction,role) in enumerate(pathf):
            time=100.+number*8.+band*.8+sweep*.19+np.arange(len(ROWS))*.008
            lc=time[:,None]+periods[None,:]/f
            actual=phase+.025*rng.normal()
            track=_route(periods[None,:],ROWS,sweep,actual,shift)
            independent=np.broadcast_to(np.linspace(-.021,1.027,FIELD_P),(len(ROWS),FIELD_P)).copy()
            independent+=rng.normal(0,.000013,independent.shape)
            ct=time[:,None]+independent/f
            halltrack=_route(independent,ROWS,sweep,actual,shift)
            if kind=='masked-edges':
                data['hall_support'][band,sweep,-1,20:100,:]=False
                data['hall_support'][band,sweep,0,80:140,:]=False
            physical=(STAGE-halltrack)@G.T
            detector=np.rint((physical@COUPLING.T+rng.normal(0,.0039,physical.shape))/LSB+OFFSET)
            data['hall_adc'][band,sweep]=detector.clip(-ADC_LIMIT,ADC_LIMIT).astype(np.int16)
            data['hall_clock_s'][band,sweep]=ct
            data['receiver_clock_s'][band,sweep]=lc
            blank_epoch=25.+number*11.+band*.7+sweep*.13+np.arange(BLANKS)*.007
            data['blank_clock_s'][band,sweep]=blank_epoch[:,None]+periods[None,:]/f
            for channel,coil in enumerate(receivers):
                curve=np.zeros(track.shape[:2])
                for target,scope,material in zip(xyz,masses,MO):
                    modes=acquired_unit_signals(track,lc,f,target,G,coil,material)
                    curve+=modes@scope
                noise=coil.noise_uv/2*np.sqrt(1+(f/5400.)**2)
                bg=_background(periods,sweep,channel,f)
                shape=curve.shape
                actual_line=curve+bg+rng.normal(0,noise,shape)
                data['receiver_adc'][band,sweep,:,:,channel]=_adc(actual_line,coil.uv_per_code)
                data['receiver_support'][band,sweep,(sweep*3+band)%len(ROWS),3:13,channel]=False
                data['receiver_support'][band,sweep,(sweep*8+band+1)%len(ROWS),80:84,channel]=False
                quiet=bg+rng.normal(0,noise,(BLANKS,P))+rng.normal(0,noise/12,(BLANKS,1))
                data['blank_adc'][band,sweep,:,:,channel]=_adc(quiet,coil.uv_per_code)
                data['blank_support'][band,sweep,3,91:98,channel]=False
                for j,(truth,tool) in enumerate(zip(MO,KNOWN)):
                    # A separate physical reference pellet is scanned at the closest surveyed row.
                    y=ROWS[int(np.argmin(abs(ROWS-tool['axis_location_mm'][1])))]
                    known_track=_route(periods[None,:],np.array([y]),sweep,actual,shift)
                    arrival=47.+number*9.+band*.48+sweep*.1+j*.037+periods[None,:]/f
                    data['reference_clock_s'][band,j,sweep]=arrival[0]
                    solo=acquired_unit_signals(known_track,arrival,f,np.asarray([tool['axis_location_mm']]),G,coil,truth)[0,:,0]
                    line=solo*tool['mass_mg']+bg+rng.normal(0,noise,P)
                    data['reference_adc'][band,j,sweep,:,channel]=_adc(line,coil.uv_per_code)
                    data['reference_support'][band,j,sweep,42:45,channel]=False
    data.update(independent_witness(rng))
    metadata={'title':EXAMPLES[kind],'origin_kind':'Synthetic inert magnetic material',
              'description':'Procedural physically simulated induction, independently jittered Hall times, separately acquired coils, blanks and standards. No instrument is controlled.',
              'visit':f'native-visit-{100+number}','fixture':'tag-cassette-mr1','datum':'raster-plate-physical-a',
              'drives':[{'id':f'freq-{int(f)}','frequency_hz':float(f),'half_scan_mm':6.44,
                        'accumulation_periods':4,'spectral_held':i==2} for i,f in enumerate(FREQUENCIES)],
              'sweeps':[{'id':f'physical-sweep-{i+1}','first_center_crossing':label,'reference_phase_rad':float(phase),'role':role}
                        for i,(phase,label,role) in enumerate(pathf)],
              'receivers':collect,'material_references':list(KNOWN),
              'hall':{'id':f'probe-independent-{number+13}','native_mT_per_code':LSB.tolist(),'zero_native_adu':OFFSET.tolist(),
                      'cross_coupling':COUPLING.tolist(),'gradient_mT_per_mm':G.tolist(),'stage_zero_mm':STAGE.tolist(),
                      'adc_limit':ADC_LIMIT,'clock_sigma_s':1.5e-8,'field_accuracy_mT':.006},
              'surveyed_imaging_window_mm':[-5.4,5.4,-5.2,5.2],'sweep_rows':len(ROWS),'receiver_samples':P,'independent_probe_samples':FIELD_P,'blank_repetitions':BLANKS,
              'camera_calibration':{'pixel_extent_mm':[[-7.,-6.],[7.,6.]],'row_orientation':'ascending y'}}
    return build(metadata,data)
