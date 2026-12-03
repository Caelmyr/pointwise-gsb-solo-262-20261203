"""Read signed ADC records without altering trace order, clocks or measured masks."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import prod
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, BadZipFile
import json

import numpy as np
from numpy.lib import format as np_format

from .units import Invalid, caption, choice, display_pair, integer, key, ordered, real, sequence, table, truth, unique


FORMAT='momentraster-induction/1'
MAX_ARCHIVE_BYTES=34*1024**2
MAX_DECODED_BYTES=115*1024**2
MAX_DEFAULT_ITEMS=15_600_000
MANDATORY={'receiver_adc','receiver_support','receiver_clock_s','hall_adc','hall_support','hall_clock_s',
           'blank_adc','blank_support','blank_clock_s','row_station_mm','reference_adc','reference_support','reference_clock_s'}
EXTRA={'calibration_site_mm','camera_adc','camera_support','frame_witness_s','field_marks_mm','field_marks_sigma_mm','calibration_blank_volts'}


def checksum(payload):
    return sha256(payload).hexdigest()


def encode_json(value):
    try:
        return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    except (ValueError,TypeError) as error:
        raise Invalid('A measured record requires finite JSON values using declared physical units.') from error


def parse_json(raw,label,limit=3_000_000):
    if len(raw)>limit:
        raise Invalid(f'{label} exceeds its readable measurement size.')
    def singleton(pairs):
        result={}
        for name,value in pairs:
            if name in result:
                raise Invalid(f'{label} has a repeated field.')
            result[name]=value
        return result
    try:
        return json.loads(raw.decode(),object_pairs_hook=singleton,parse_constant=lambda value: disallow_nan(value,label))
    except (UnicodeDecodeError,json.JSONDecodeError) as error:
        raise Invalid(f'{label} requires correctly encoded UTF-8 JSON.') from error


def disallow_nan(value,label):
    raise Invalid(f'{label} contains a nonfinite recorded quantity {value}.')


def array_content(value):
    buffer=BytesIO()
    np.save(buffer,np.asarray(value),allow_pickle=False)
    return buffer.getvalue()


def zip_members(data):
    buffer=BytesIO()
    with ZipFile(buffer,'w',compression=ZIP_DEFLATED,compresslevel=4) as raw:
        for name,payload in data.items():
            here=ZipInfo(name,(2025,4,1,0,0,0))
            here.compress_type=ZIP_DEFLATED
            here.external_attr=0o100644<<16
            raw.writestr(here,payload,compresslevel=4)
    return buffer.getvalue()


def _sha_field(expected):
    if not isinstance(expected,str) or len(expected)!=64 or any(x not in '0123456789abcdef' for x in expected):
        raise Invalid('Every independent coil or probe member needs its lowercase SHA-256.')
    return expected


def _opening(payload):
    if not 0<len(payload)<=MAX_ARCHIVE_BYTES:
        raise Invalid('Choose a native series ZIP no larger than 34 MiB.')
    try:
        with ZipFile(BytesIO(payload)) as containing:
            entries=containing.infolist()
            names=set(one.filename for one in entries)
            if len(entries)!=len(names) or len(entries)>32 or sum(x.file_size for x in entries)>MAX_DECODED_BYTES:
                raise Invalid('The archive has repeated members or exceeds the original expanded size.')
            if 'induction.json' not in names:
                raise Invalid('The native archive needs its induction.json calibration and identity.')
            meta=table(parse_json(containing.read('induction.json'),'Native induction manifest',500_000),'Native induction manifest')
            if meta.get('format')!=FORMAT:
                raise Invalid(f'Choose an original using native format {FORMAT}.')
            hashes=table(meta.get('original_sha256'),'Verified physical original hashes')
            if not MANDATORY<=set(hashes)<=MANDATORY|EXTRA:
                raise Invalid('The input omits a native coil, field, blank or calibrated reference channel.')
            expected={f'original/{name}.npy' for name in hashes}|{'induction.json'}
            if names!=expected:
                raise Invalid('The ZIP members do not exactly match the declared original numerical records.')
            records={}
            for name,hash_expected in hashes.items():
                segment=containing.read(f'original/{name}.npy')
                if checksum(segment)!=_sha_field(hash_expected):
                    raise Invalid(f'Native array {name} differs from its recorded byte identity.')
                records[name]=segment
            return meta,records
    except (BadZipFile,EOFError,KeyError,RuntimeError,NotImplementedError) as error:
        raise Invalid('The native induction ZIP is not an intact local archive.') from error


def decode_array(payload,name,kind,shape=None,maximum=MAX_DEFAULT_ITEMS):
    display=BytesIO(payload)
    try:
        version=np_format.read_magic(display)
        if version==(1,0):
            layout=np_format.read_array_header_1_0(display,max_header_size=2400)
        elif version==(2,0):
            layout=np_format.read_array_header_2_0(display,max_header_size=2400)
        else:
            raise Invalid(f'{name} needs a locally readable NumPy header.')
        dimensions,transposed,dtype=layout
        if transposed or dtype.kind not in kind or dtype.hasobject:
            raise Invalid(f'{name} must use the native C-order numerical type.')
        if not dimensions or len(dimensions)>7 or any(n<1 for n in dimensions) or prod(dimensions)>maximum:
            raise Invalid(f'{name} exceeds the supported original axis dimensions.')
        if shape is not None and dimensions!=tuple(shape):
            raise Invalid(f'{name} must preserve native array axes {tuple(shape)}.')
        size=prod(dimensions)*dtype.itemsize
        start=display.tell()
        if len(payload)-start!=size:
            raise Invalid(f'{name} array bytes do not match its declared physical axes.')
        signal=np.frombuffer(payload,dtype=dtype,offset=start).reshape(dimensions)
        if dtype.kind=='f' and not np.isfinite(signal).all():
            raise Invalid(f'{name} has a nonfinite coordinate or instrument reading.')
        signal.setflags(write=False)
        return signal
    except (EOFError,ValueError,TypeError) as error:
        if isinstance(error,Invalid):
            raise
        raise Invalid(f'{name} must contain a numerical original measurement.') from error


def decode_supported(payload,name,shape):
    raw=decode_array(payload,name,'bu',shape)
    if raw.dtype.itemsize!=1 or np.any(raw>1):
        raise Invalid(f'{name} needs measured binary support in the original order.')
    return raw.astype(bool,copy=False)


@dataclass(frozen=True)
class Drive:
    id: str
    hz: float
    half_span_mm: float
    rotations: int
    hold: bool

    @classmethod
    def read(cls,info):
        one=table(info,'Actual drive frequency')
        return cls(key(one.get('id'),'Physical drive identity'),
                   real(one.get('frequency_hz'),'Actual drive frequency in Hz',5.,120000.),
                   real(one.get('half_scan_mm'),'Actual field-free point half travel in mm',.05,250.),
                   integer(one.get('accumulation_periods'),'Physically accumulated periods',1,60),
                   truth(one.get('spectral_held',False),'Positive holdout status'))

    def public(self):
        return {'id':self.id,'frequency_hz':self.hz,'half_scan_mm':self.half_span_mm,
                'accumulation_periods':self.rotations,'spectral_held':self.hold}


@dataclass(frozen=True)
class Sweep:
    id: str
    direction: str
    phase_rad: float
    use: str

    @classmethod
    def read(cls,info):
        one=table(info,'Actual directional sweep')
        return cls(key(one.get('id'),'Actual independent sweep ID'),
                   choice(one.get('first_center_crossing'),'First recorded central sweep direction',('increasing x','decreasing x')),
                   real(one.get('reference_phase_rad'),'Independent phase epoch radians',-6.284,6.284),
                   choice(one.get('role'),'Sweep use',('training','held','audit')))

    def public(self):
        return {'id':self.id,'direction':self.direction,'reference_phase_rad':self.phase_rad,'role':self.use}


@dataclass(frozen=True)
class Receiver:
    id: str
    uv_per_code: float
    adc_full_scale: int
    gain_v_per_moment_rate: float
    delay_s: float
    noise_uv: float
    position_mm: tuple
    sensitivity_width_mm: float

    @classmethod
    def read(cls,info):
        one=table(info,'Independent electrical receiver calibration')
        return cls(key(one.get('id'),'Receiver label'),real(one.get('uv_per_code'),'Native voltage scale (µV/code)',1e-7,10000.),
                   integer(one.get('adc_full_scale'),'Signed original ADC full scale',128,32767),
                   real(one.get('gain_v_per_moment_rate'),'Calibration gain of voltage to moment rate',1e-12,30.),
                   real(one.get('delay_s'),'Measured phase delay in seconds',-1.,1.),
                   real(one.get('independent_noise_uv'),'Voltage noise reference floor in µV',1e-6,1e6),
                   display_pair(one.get('coil_center_mm'),'Independent pickup center location in mm',-1e4,1e4),
                   real(one.get('coil_radius_mm'),'Independently measured receiving profile radius',.4,1e4))

    def public(self):
        return {'id':self.id,'uv_per_code':self.uv_per_code,'adc_full_scale':self.adc_full_scale,
                'gain_v_per_moment_rate':self.gain_v_per_moment_rate,'measured_phase_delay_s':self.delay_s,
                'independent_voltage_noise_uv':self.noise_uv,'coil_center_mm':self.position_mm,'coil_radius_mm':self.sensitivity_width_mm}


@dataclass(frozen=True)
class Tracer:
    id: str
    name: str
    mass_mg: float
    saturation_mT: float
    tau_us: float
    xy_mm: tuple
    temperature_C: float

    @classmethod
    def read(cls,info):
        one=table(info,'Independently identified straight material reference')
        return cls(key(one.get('id'),'Material reference ID'),caption(one.get('label'),'Material reference label',150),
                   real(one.get('mass_mg'),'Independently weighed reference magnetic mass in mg',1e-5,1e4),
                   real(one.get('saturation_mT'),'Physical effective strength scale in mT',1e-4,400.),
                   real(one.get('prior_tau_us'),'Reference material relaxation estimate in µs',.001,5000.),
                   display_pair(one.get('axis_location_mm'),'Physically surveyed reference center in mm',-250.,250.),
                   real(one.get('temperature_c'),'Actual temperature in degrees C',-30.,190.))

    def public(self):
        return {'id':self.id,'label':self.name,'mass_mg':self.mass_mg,'saturation_mT':self.saturation_mT,'prior_tau_us':self.tau_us,
                'axis_location_mm':list(self.xy_mm),'actual_temperature_c':self.temperature_C}


@dataclass(frozen=True)
class Hall:
    sensor_id: str
    field_per_code: tuple
    dc_offset: tuple
    coupling: tuple
    gradient: tuple
    field_zero_mm: tuple
    maximum_code: int
    clock_sigma_s: float
    accuracy_mT: float

    @classmethod
    def read(cls,info):
        row=table(info,'Independent two-axis field-probe calibration')
        matrices=[]
        for option in ('cross_coupling','gradient_mT_per_mm'):
            raw=sequence(row.get(option),option,2,2)
            units=tuple(display_pair(part,option,-250.,250.) for part in raw)
            det=float(np.linalg.det(units))
            if abs(det)<1e-7:
                raise Invalid(f'{option} cannot map both actual physical axes independently.')
            matrices.append(units)
        return cls(key(row.get('id'),'Hall calibration source identity'),
                   display_pair(row.get('native_mT_per_code'),'Actual Hall mT/code',1e-8,30.),
                   display_pair(row.get('zero_native_adu'),'Actual field-zero ADC offsets',-32000.,32000.),
                   matrices[0],matrices[1],
                   display_pair(row.get('stage_zero_mm'),'Independent mechanical zero in mm',-250.,250.),
                   integer(row.get('adc_limit'),'Maximum absolute Hall ADC code',128,32767),
                   real(row.get('clock_sigma_s'),'Shared-clock Hall uncertainty in seconds',1e-12,.08),
                   real(row.get('field_accuracy_mT'),'Independent magnetic response uncertainty mT',1e-8,30.))

    def public(self):
        return {'id':self.sensor_id,'mT_per_code':list(self.field_per_code),'zero_adc':list(self.dc_offset),
                'cross_coupling':self.coupling,'gradient_mT_per_mm':self.gradient,'stage_zero_mm':self.field_zero_mm,
                'adc_limit':self.maximum_code,'clock_sigma_s':self.clock_sigma_s,'field_accuracy_mT':self.accuracy_mT}


@dataclass(frozen=True)
class Observation:
    label: str
    native_kind: str
    description: str
    visit: str
    fixture: str
    datum: str
    drives: tuple[Drive,...]
    sweeps: tuple[Sweep,...]
    receivers: tuple[Receiver,...]
    tracers: tuple[Tracer,...]
    hall: Hall
    nrows: int
    native_points: int
    field_points: int
    nblanks: int
    parts: dict
    metadata: dict
    content: str

    @property
    def id(self):
        return 'induction-'+self.content[:24]

    @property
    def ordered_shape(self):
        return len(self.drives),len(self.sweeps),self.nrows,self.native_points,len(self.receivers)

    @property
    def stage_hash(self):
        bits=array_content(self.parts['row_station_mm'])+encode_json({'survey':self.datum,'gradient':self.hall.gradient})
        return checksum(bits)

    def lookup(self,label,collection):
        selection=collection[0].id if label is None else key(label,'Actual native setting')
        for ix,one in enumerate(collection):
            if one.id==selection:
                return ix,one
        raise Invalid('This native record does not contain the selected measured setting.')

    def band(self,label=None):
        return self.lookup(label,self.drives)

    def sweep(self,label=None):
        return self.lookup(label,self.sweeps)

    def receiver(self,label=None):
        return self.lookup(label,self.receivers)

    def material(self,label=None):
        return self.lookup(label,self.tracers)

    def public(self):
        return {'archive_id':self.id,'archive_sha256':self.content,'title':self.label,'origin_kind':self.native_kind,
                'provenance':self.description,'native_visit':self.visit,'fixture':self.fixture,'survey_datum':self.datum,
                'stage_hash':self.stage_hash,'acquisition_shape':self.ordered_shape,'calibration_points':self.field_points,
                'actually_recorded_blank_repetitions':self.nblanks,'sweeps':[x.public() for x in self.sweeps],
                'drives':[x.public() for x in self.drives],'receivers':[x.public() for x in self.receivers],
                'material_references':[x.public() for x in self.tracers],'hall_metadata':self.hall.public()}


def _clocks(raw,name,shape):
    times=decode_array(raw[name],name,'f',shape)
    if np.any(np.diff(times,axis=-1)<=0) or np.max(abs(times))>9.5e8 or np.min(times)<0:
        raise Invalid(f'{name} requires independent finite timestamps in strict positive acquisition order.')
    return times


def _adc(raw,name,shape,maximum):
    value=decode_array(raw[name],name,'i',shape)
    if value.dtype.itemsize!=2:
        raise Invalid(f'{name} preserves signed 16-bit instrument counts.')
    if np.max(abs(value.astype(np.int32)))>maximum:
        raise Invalid(f'{name} includes ADC words outside their calibrated range.')
    return value


def _measure_fields(raw,shape,number_material,probe_points,blanks,max_rx,max_hall):
    f,d,r,t,c=shape
    hall_trace=(f,d,r,probe_points)
    blank_trace=(f,d,blanks,t)
    material_trace=(f,number_material,d,t)
    shapes={'receiver_adc':shape,'receiver_support':shape,'receiver_clock_s':shape[:-1],
            'hall_adc':(*hall_trace,2),'hall_support':(*hall_trace,2),'hall_clock_s':hall_trace,
            'blank_adc':(*blank_trace,c),'blank_support':(*blank_trace,c),'blank_clock_s':blank_trace,
            'reference_adc':(*material_trace,c),'reference_support':(*material_trace,c),'reference_clock_s':material_trace}
    data={}
    for name,need in shapes.items():
        if name.endswith('_adc'):
            data[name]=_adc(raw,name,need,max_hall if name.startswith('hall') else max_rx)
        elif name.endswith('_support'):
            data[name]=decode_supported(raw[name],name,need)
        else:
            data[name]=_clocks(raw,name,need)
    rows=decode_array(raw['row_station_mm'],'surveyed plane row centers','f',(r,))
    ordered(rows,'Actual surveyed row stations')
    if np.max(abs(rows))>10000.:
        raise Invalid('The surveyed station positions exceed the supported physical scale.')
    data['row_station_mm']=rows
    return data


def _optional_fields(raw,raster):
    pieces={}
    if any(label in raw for label in ('camera_adc','camera_support','frame_witness_s')):
        if not all(label in raw for label in ('camera_adc','camera_support','frame_witness_s')):
            raise Invalid('Independent camera witnesses must retain their original mask and clock.')
        counts=decode_array(raw['camera_adc'],'Actual calibration camera original','u',maximum=7_200_000)
        if counts.ndim!=3 or counts.dtype.itemsize!=2 or len(counts)>32 or min(counts.shape[-2:])<12:
            raise Invalid('The camera witness needs up to 32 native unsigned 16-bit frames.')
        mask=decode_supported(raw['camera_support'],'Camera witness mask',counts.shape)
        t=_clocks(raw,'frame_witness_s',(len(counts),))
        pieces|={'camera_adc':counts,'camera_support':mask,'frame_witness_s':t}
    if any(label in raw for label in ('field_marks_mm','field_marks_sigma_mm','calibration_site_mm')):
        for name in ('field_marks_mm','field_marks_sigma_mm','calibration_site_mm'):
            if name not in raw:
                raise Invalid('Survey witnesses need offered positions, measured positions and their independent precision.')
        mark=decode_array(raw['field_marks_mm'],'Independent surveyed field position markers','f')
        uncertainty=decode_array(raw['field_marks_sigma_mm'],'Independent mark precision','f',mark.shape)
        site=decode_array(raw['calibration_site_mm'],'Surveyed calibration mark positions','f',mark.shape)
        if mark.ndim!=2 or mark.shape[1]!=2 or not 4<=len(site)<=900 or (uncertainty<=0).any():
            raise Invalid('Each independent field witness needs signed coordinates and per-axis standard error.')
        pieces|={'field_marks_mm':mark,'field_marks_sigma_mm':uncertainty,'calibration_site_mm':site}
    if 'calibration_blank_volts' in raw:
        data=decode_array(raw['calibration_blank_volts'],'Additional independent blank voltage samples','f')
        if data.ndim!=3 or data.shape[-1]!=raster[-1]:
            raise Invalid('Additional measured blank records need repeat, sample and coil axes.')
        pieces['calibration_blank_volts']=data
    return pieces


def _instrument_clock_context(data,drives,receivers):
    actual_hz=np.asarray([row.hz for row in drives])
    clock_fields=('receiver_clock_s','reference_clock_s','blank_clock_s','hall_clock_s')
    for name in clock_fields:
        physical=data[name]
        frequency=actual_hz.reshape(-1,*([1]*(physical.ndim-2)))
        periods=np.ptp(physical,axis=-1)*frequency
        minimum=.62 if name!='hall_clock_s' else .68
        maximum=1.34 if name!='hall_clock_s' else 1.55
        cadence=np.median(np.diff(physical,axis=-1),axis=-1)*frequency
        if np.any((periods<minimum)|(periods>maximum)) or np.any(cadence>=.15):
            raise Invalid(f'{name} does not span its own declared physical induction cycle.')
    maxima=np.asarray([one.adc_full_scale for one in receivers])
    for channel in ('receiver_adc','blank_adc','reference_adc'):
        source=data[channel]
        if np.any(abs(source.astype(np.int32))>maxima):
            raise Invalid('A receiver channel contains native words outside its own measured ADC limits.')
    return data


def read(original):
    meta,raw=_opening(original)
    drives=tuple(Drive.read(one) for one in sequence(meta.get('drives'),'Actual acquired frequencies',1,9))
    unique([one.id for one in drives],'Frequency IDs')
    ordered([one.hz for one in drives],'Physical frequency order')
    sweeps=tuple(Sweep.read(one) for one in sequence(meta.get('sweeps'),'Independent sweep captures',2,6))
    unique([one.id for one in sweeps],'Independent sweep IDs')
    receivers=tuple(Receiver.read(one) for one in sequence(meta.get('receivers'),'Independently calibrated receive channels',1,12))
    unique([one.id for one in receivers],'Receiver identities')
    tracers=tuple(Tracer.read(one) for one in sequence(meta.get('material_references'),'Measured calibrated reference specimens',1,8))
    unique([one.id for one in tracers],'Material identities')
    hall=Hall.read(meta.get('hall'))
    nrows=integer(meta.get('sweep_rows'),'Physical distinct row locations',4,106)
    points=integer(meta.get('receiver_samples'),'Original receiver sites per period',80,4000)
    field_points=integer(meta.get('independent_probe_samples'),'Original independent calibration samples per period',25,4000)
    ref=integer(meta.get('blank_repetitions'),'Actually observed blank periods',2,40)
    shape=(len(drives),len(sweeps),nrows,points,len(receivers))
    values=_measure_fields(raw,shape,len(tracers),field_points,ref,max(v.adc_full_scale for v in receivers),hall.maximum_code)
    values|=_optional_fields(raw,shape)
    _instrument_clock_context(values,drives,receivers)
    return Observation(caption(meta.get('title'),'Native acquisition name'),
                choice(meta.get('origin_kind'),'Source declaration',('Synthetic inert magnetic material','Independent instrument observation')),
                caption(meta.get('description'),'Acquisition provenance',1000),
                key(meta.get('visit'),'Unique physical acquisition visit'),
                key(meta.get('fixture'),'Inspected magnetic fixture'),
                key(meta.get('datum'),'Native survey datum'),drives,sweeps,receivers,tracers,hall,
                nrows,points,field_points,ref,values,meta,checksum(original))


def build(meta,arrays):
    packed={name:array_content(value) for name,value in arrays.items()}
    manifest=dict(meta,format=FORMAT,original_sha256={name:checksum(raw) for name,raw in packed.items()})
    value=zip_members({'induction.json':encode_json(manifest),**{f'original/{name}.npy':raw for name,raw in packed.items()}})
    read(value)
    return value
