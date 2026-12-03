"""Periodic induction model for passive magnetic material in the measured field plane."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.fft import rfft, irfft, rfftfreq

from .units import Invalid, integer, real


V_TO_UV=1e6
US_TO_S=1e-6


def langevin(field):
    values=np.asarray(field,float)
    probe=abs(values)<.047
    result=np.zeros_like(values)
    small=values[probe]
    big=values[~probe]
    result[probe]=small*(1/3+small**2*(-1/45+small**2*(2/945-small**2/4725)))
    result[~probe]=1/np.tanh(big)-np.reciprocal(big)
    return result


def langevin_derivative(field):
    origin=np.asarray(field,float)
    near=abs(origin)<.05
    values=np.zeros_like(origin)
    small=origin[near]**2
    values[near]=1/3+small*(-1/15+small*(2/189-small/675))
    far=abs(origin[~near])
    exp=np.exp(-2*far)
    values[~near]=np.reciprocal(far**2)-4*exp/np.square(1-exp)
    return values


def local_magnetization(positions,sources,gradient,saturation):
    target=np.asarray(positions)
    look=np.asarray(sources)
    if target.shape[-1]!=2 or look.ndim!=2 or look.shape[-1]!=2:
        raise Invalid('Physical magnetization needs actual two-dimensional field and material coordinates.')
    delta=target[...,None,:]-look
    local=delta@np.asarray(gradient).T
    field=np.linalg.norm(local,axis=-1)
    ratio=np.divide(local[...,0],field,out=np.zeros_like(field),where=field>1e-12)
    return langevin(field/saturation)*ratio


def receiver_gain(coil,sources):
    x,y=(np.asarray(sources)-coil.position_mm).T
    square=(x*x+y*y)/(coil.sensitivity_width_mm**2)
    return coil.gain_v_per_moment_rate*V_TO_UV*np.power(1+square,-1.5)


def native_phase(clock,frequency):
    data=np.asarray(clock,dtype=float)
    return (data-data[...,0,None])*frequency


def standardize_cycle(quantity,actual_phase):
    """Periodic linear evaluation of a fitted track on the true instrument phase grid."""
    data=np.asarray(quantity)
    frequency=np.asarray(actual_phase)
    if data.ndim!=3 or frequency.shape!=data.shape[:2]:
        raise Invalid('A time-varying field matrix needs sweep-row, native-sample and candidate axes.')
    rows,native,candidates=data.shape
    grid=np.arange(native)/native
    output=np.empty_like(data)
    if np.max(abs(frequency-grid))<1e-8:
        return data.copy()
    for i in range(rows):
        origin=np.mod(frequency[i],1.)
        order=np.argsort(origin)
        physical=origin[order]
        samples=data[i,order]
        if np.any(np.diff(physical)<1e-8):
            raise Invalid('The declared receiver period repeats phase samples after physical clock conversion.')
        here=np.r_[physical[-1]-1,physical,physical[0]+1]
        source=np.concatenate((samples[-1:],samples,samples[:1]))
        after=np.clip(np.searchsorted(here,grid),1,len(here)-1)
        before=after-1
        fraction=(grid-here[before])/(here[after]-here[before])
        output[i]=(1-fraction[:,None])*source[before]+fraction[:,None]*source[after]
    return output


def on_actual_clock(quantity,actual_phase):
    dataset=np.asarray(quantity)
    sections,times,_=dataset.shape
    anchor=np.mod(actual_phase,1)*times
    left=np.floor(anchor).astype(int)
    fraction=anchor-left
    a=left%times
    b=(left+1)%times
    row=np.arange(sections)[:,None]
    return dataset[row,a]*(1-fraction[...,None])+dataset[row,b]*fraction[...,None]


def transfer_law(frequency,period_length,tau_us,receiver_delay=0.,drop=0):
    harmonics=rfftfreq(period_length)*period_length*frequency
    w=2*np.pi*harmonics
    dynamic=1j*w/(1+1j*w*(tau_us*US_TO_S))
    electronics=np.exp(-1j*w*receiver_delay)
    combined=dynamic*electronics
    if drop:
        combined[:drop+1]=0.
    if period_length%2==0:
        combined[-1]=combined[-1].real
    return combined


def response_on_clock(equilibrium,clock,frequency,tau_us,receiver_delay=0.,drop=0):
    supported=native_phase(clock,frequency)
    uniform=standardize_cycle(equilibrium,supported)
    operator=transfer_law(frequency,uniform.shape[1],tau_us,receiver_delay,drop)
    coefficient=rfft(uniform,axis=1)*operator[None,:,None]
    synthetic=irfft(coefficient,n=uniform.shape[1],axis=1)
    return on_actual_clock(synthetic,supported)


@dataclass(frozen=True)
class Material:
    id: str
    saturation_mT: float
    tau_us: float
    gain_factor: float

    @classmethod
    def from_reference(cls,source):
        return cls(source.id,source.saturation_mT,source.tau_us,1.)

    def public(self):
        return {'material_id':self.id,'verified_saturation_mT':self.saturation_mT,
                'verified_relaxation_us':self.tau_us,'signal_scale_from_independent_reference':self.gain_factor}


def acquired_unit_signals(positions,clock,frequency,cell_locations,gradient,coil,material,drop=0):
    shape=local_magnetization(positions,cell_locations,gradient,material.saturation_mT)
    volt=response_on_clock(shape,clock,frequency,material.tau_us,coil.delay_s,drop)
    return volt*receiver_gain(coil,cell_locations)[None,None,:]*material.gain_factor


@dataclass(frozen=True)
class PhysicalGrid:
    x: np.ndarray
    y: np.ndarray

    @classmethod
    def initialize(cls,x_range,y_range,width,height):
        width=integer(width,'Number of physical x reconstruction cells',8,84)
        height=integer(height,'Number of physical y reconstruction cells',4,64)
        if width*height>1600:
            raise Invalid('The physical reconstruction grid has at most 1600 cells.')
        x=np.linspace(*x_range,width)
        y=np.linspace(*y_range,height)
        if min(np.diff(x))<=0 or min(np.diff(y))<=0:
            raise Invalid('The native coordinate measurement must support positive plane spacing.')
        return cls(x,y)

    @cached_property
    def positions(self):
        x,y=np.meshgrid(self.x,self.y)
        return np.column_stack((x.ravel(),y.ravel()))

    @property
    def size(self):
        return len(self.x)*len(self.y)

    @property
    def shape(self):
        return len(self.y),len(self.x)

    @property
    def cell_mm2(self):
        return float((self.x[1]-self.x[0])*(self.y[1]-self.y[0]))

    def public(self):
        return {'x_mm':self.x.tolist(),'y_mm':self.y.tolist(),'shape':list(self.shape),
                'physical_support_area_per_cell_mm2':self.cell_mm2}


def waveform_resolution(frequency,tau_us,half_scan_mm,saturation_mT,gradient_mT_mm):
    f=real(frequency,'Drive frequency',1,120000)
    tau=real(tau_us,'Relaxation time in µs',0.001,6000.)
    x=real(half_scan_mm,'Field-free half span in mm',.01,1000.)
    saturation=real(saturation_mT,'Magnetic unsaturation scale in mT',.00001,1000.)
    slope=real(gradient_mT_mm,'Physical field gradient magnitude in mT/mm',.0001,1000.)
    travel=np.linspace(-6,6,11999)
    kernel=langevin_derivative(travel)
    ordinary=travel[kernel>=kernel.max()/2]
    native=float(np.ptp(ordinary))*saturation/slope
    response_margin=2*np.pi*f*x*tau*US_TO_S
    return {'intrinsic_1d_spread_full_half_max_mm':native,'nominal_spatial_lag_at_center_mm':response_margin,
            'central_scanning_speed_mm_s':2*np.pi*f*x,'field_strength_per_mm':slope,
            'basis':'Intrinsic equilibrium 1D material response and linearized central lag at the measured drive.'}
