"""Report where actual field, pickup and time support jointly permit a measurement."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from .tracking import Geometry
from .units import integer


@dataclass(frozen=True)
class SupportPlane:
    disabled: np.ndarray
    capped: np.ndarray
    survey_missing: np.ndarray
    physical: np.ndarray
    native_count: np.ndarray

    @classmethod
    def read(cls,native,band,sweep,coil,geometry):
        arrays=native.parts
        shape=arrays['receiver_support'][band,sweep,:,:,coil]
        raw=arrays['receiver_adc'][band,sweep,:,:,coil]
        caps=(np.abs(raw.astype(np.int32))>=native.receivers[coil].adc_full_scale)&shape
        track=geometry.sweep(sweep)
        support=track.covered
        keep=shape&~caps&support
        return cls(~shape,caps,shape&~caps&~support,keep,raw)

    @property
    def classes(self):
        sparse=np.zeros(self.physical.shape,dtype=np.uint8)
        sparse[self.disabled]=1
        sparse[self.capped]=2
        sparse[self.survey_missing]=3
        return sparse

    @property
    def aggregation(self):
        return {'supported_original_receiver_and_field':int(self.physical.sum()),
                'received_unusable_due_adc_range':int(self.capped.sum()),
                'missing_original_voltage_support':int(self.disabled.sum()),
                'received_in_range_but_no_hall_trajectory':int(self.survey_missing.sum())}

    @property
    def counts_by_row(self):
        return np.stack([self.physical,self.capped,self.disabled,self.survey_missing]).sum(axis=-1).T


def _outage_runs(value):
    source=np.asarray(value,bool)
    sent=np.flatnonzero(np.diff(np.r_[False,source,False].astype(int)))
    starts,lasts=sent[::2],sent[1::2]
    return list(zip(starts.tolist(),lasts.tolist()))


def _physical_report(plane,native,band,sweep,minimum):
    reference=native.parts['receiver_clock_s'][band,sweep]
    data=[]
    for i,columns in enumerate(plane.counts_by_row):
        interruptions=_outage_runs(~plane.physical[i])
        clock=reference[i]
        payload=[]
        for a,b in interruptions:
            if b-a<minimum:
                continue
            low,high=clock[a],clock[b-1]
            payload.append({'lost_native_address_span':[a,b-1],'first_lost_clock_s':float(low),'last_lost_clock_s':float(high),
                            'duration_between_observed_anchors_s':float(clock[min(b,len(clock)-1)]-clock[max(0,a-1)]),
                            'loss_classes_in_interval':np.unique(plane.classes[i,a:b]).tolist()})
        data.append({'survey_row_y_mm':float(native.parts['row_station_mm'][i]),
                     'count_of_joint_clipped_masked_and_missing_field_readings':columns.tolist(),
                     'longest_native_missing_span':max((b-a for a,b in interruptions),default=0),
                     'actual_named_span_reasons':payload})
    return data


def support_view(native,band,sweep,coil,minimum=4):
    scope=integer(minimum,'Minimum missing span for timing analysis',1,120)
    model=Geometry(native,band)
    source=SupportPlane.read(native,band,sweep,coil,model)
    grouped,count=label(~source.physical)
    detections=[]
    for id in range(1,count+1):
        included=grouped==id
        amount=int(included.sum())
        if amount<scope:
            continue
        y,x=np.where(included)
        detected=source.classes[included]
        labels,counts=np.unique(detected,return_counts=True)
        detections.append({'number_of_consecutive_grid_holes':amount,
                           'raw_start_stop_witness_row':[int(y.min()),int(y.max())],
                           'native_time_sample_bounds':[int(x.min()),int(x.max())],
                           'physical_survey_full_row_mm':[float(native.parts['row_station_mm'][y.min()]),float(native.parts['row_station_mm'][y.max()])],
                           'native_support_loss_types':dict(zip(labels.astype(str).tolist(),counts.tolist()))})
    detections.sort(key=lambda line:line['number_of_consecutive_grid_holes'],reverse=True)
    data=source.aggregation
    return {'sample_band':native.drives[band].public(),'actual_scan':native.sweeps[sweep].public(),
            'physical_coil':native.receivers[coil].public(),'layer':{'values':source.classes.tolist(),
                    'support':np.ones(source.classes.shape,bool).tolist(),'row_station_mm':native.parts['row_station_mm'].tolist(),
                    'unit':'0 supported, 1 missing voltage, 2 clipped ADC, 3 no physical field'},
            'actual_measured_admission_counts':data,'actual_independently_observed_usable_fraction':data['supported_original_receiver_and_field']/source.physical.size,
            'long_acquisition_gaps':detections[:80],'sweep_loss_inventory':_physical_report(source,native,band,sweep,scope)}


def common_coil_periods(native,band,sweep):
    geometry=Geometry(native,band)
    observed=[SupportPlane.read(native,band,sweep,ci,geometry) for ci,_ in enumerate(native.receivers)]
    masks=np.stack([one.physical for one in observed])
    count=masks.sum(axis=0)
    offered=native.parts['receiver_clock_s'][band,sweep]
    supports=[{'native_row':i,'sweep_row_mm':float(native.parts['row_station_mm'][i]),'physically_any_received':int((row>0).sum()),
               'actual_all_received':int((row==len(observed)).sum()),'native_receiver_time_window_s':[float(offered[i,0]),float(offered[i,-1])]}
              for i,row in enumerate(count)]
    shared=[]
    for i,one in enumerate(observed):
        for j,two in enumerate(observed[:i]):
            both=one.physical&two.physical
            any_=one.physical|two.physical
            shared.append({'shared_independent_current_channel_ids':[native.receivers[i].id,native.receivers[j].id],
                           'both_physically_covered':int(both.sum()),'either_physically_covered':int(any_.sum()),
                           'fraction_of_coil_overlap':float(both.sum()/max(any_.sum(),1)),
                           'only_first_measured':int((one.physical&~two.physical).sum()),
                           'only_second_measured':int((two.physical&~one.physical).sum())})
    return {'physical_band':native.drives[band].public(),'physical_sweep':native.sweeps[sweep].public(),
            'physically_shared_time_records':supports,'live_coil_overlap':shared,
            'coil_count_in_actual_native_plane':{'values':count.tolist(),'support':(count>0).tolist(),
                                               'row_station_mm':native.parts['row_station_mm'].tolist(),'unit':'actual seen channels'}}
