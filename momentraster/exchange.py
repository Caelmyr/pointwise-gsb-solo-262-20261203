"""Check exact independent originals and spatial products preserved in a measurement bundle."""

from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile, ZipFile
import re

import numpy as np
from PIL import Image, UnidentifiedImageError

from .archive import (MAX_ARCHIVE_BYTES, checksum, decode_array, decode_supported, encode_json, parse_json, read)
from .field_seat import MAX_FIELD_SEAT_BYTES, parse_field_seat
from .library import SAFE_REPORT, token
from .map_bundle import SpatialMap
from .units import Invalid, sequence, table


MAX_EXCHANGE_BYTES=93*1024**2
MAX_EXPANDED_BYTES=134*1024**2
RECEIPT_PATH='measurement.json'
KNOW_MAP=('map/physical.png','map/values.csv','map/spatial.json','map/values.npy','map/support.npy','map/x_mm.npy','map/y_mm.npy')
FIELD_SEAT_RE=re.compile(r'field-seat/\d+-fieldseat-[0-9a-f]{24}\.npz\Z')
RETURN_ORIGINAL_RE=re.compile(r'return-originals/\d+-induction-[0-9a-f]{24}\.zip\Z')


def _load(container,name,literal_cap):
    try:
        member=container.getinfo(name)
    except KeyError as error:
        raise Invalid(f'The exchange lacks its exact measured member {name}.') from error
    if not 0<member.file_size<=literal_cap:
        raise Invalid(f'The exchanged measured member {name} exceeds the allowed size.')
    try:
        return container.read(member)
    except (BadZipFile,RuntimeError,NotImplementedError) as error:
        raise Invalid('An exact physical exchange member failed to decode.') from error


def _digest(value,label):
    if not isinstance(value,str) or len(value)!=64 or any(ch not in '0123456789abcdef' for ch in value):
        raise Invalid(f'{label} needs its full bytewise SHA-256 identifier.')
    return value


@dataclass(frozen=True)
class PacketOriginal:
    id: str
    name: str
    file: str
    observation: object
    raw: bytes

    @classmethod
    def read(cls,scope,row,slot):
        one=table(row,'Original inclusion evidence')
        identity=token(one.get('native_archive_id'),'original')
        path=f'originals/{slot+1}-{identity}.zip'
        if one.get('member_path')!=path:
            raise Invalid('The exchanged original path and independent acquisition identity differ.')
        data=_load(scope,path,MAX_ARCHIVE_BYTES)
        report=read(data)
        if report.content!=_digest(one.get('sha256'),'Exact native original') or report.id!=identity:
            raise Invalid('The exact electromagnetic original differs from the recorded bundle digest.')
        return cls(identity,str(one.get('retained_name')),path,report,data)

    def public(self):
        return {'id':self.id,'contained_zip_path':self.file,'source_filename':self.name,'retained_source_sha256':self.observation.content,
                'physical_visit':self.observation.visit,'actual_fixture':self.observation.fixture,'origin':self.observation.native_kind}


@dataclass(frozen=True)
class Packet:
    bundle_hash: str
    recipe: dict
    result: dict
    originals: tuple
    map_proof: dict | None
    field_seats: tuple = ()
    return_originals: tuple = ()

    def public(self):
        return {'exchange_sha256':self.bundle_hash,'actual_request':self.recipe,'measured_record':self.result,
                'native_sources':[one.public() for one in self.originals],'exact_numeric_image':self.map_proof,
                'field_seat_sources':[{k:v for k,v in one.items() if k!='raw'} for one in self.field_seats],
                'return_capture_sources':[{k:v for k,v in one.items() if k!='raw'} for one in self.return_originals],
                'passed_kept_bytes':True}

    def restore(self,library):
        from .operations import execute
        for item in self.originals:
            record,_=library.ingest(item.name,item.raw)
            if record.id!=item.id:
                raise Invalid('The receiving physical library and original archive identities disagree.')
        for item in self.return_originals:
            record,_=library.ingest(item['retained_name'],item['raw'])
            if record.id!=item['native_archive_id']:
                raise Invalid('The return capture identity disagrees with the exchanged archive.')
        for item in self.field_seats:
            library.ingest_field_seat(item['retained_name'],item['raw'])
        retake=execute(library,self.recipe)
        outcome=retake.imprint
        identity=outcome['id']
        current=outcome['measurement_sha256']
        expected=self.result['measurement_sha256']
        if current!=expected:
            return {'original_receipt':expected,'new_measured_receipt':current,'exact_match':False,
                    'restored_finding':False,'physical_sources_imported':len(self.originals)}
        saved=library.save(identity,self.result['finding_name'],self.result.get('finding_notes',''))
        return {'original_receipt':expected,'new_measured_receipt':current,'exact_match':True,
                'restored_finding':True,'calculation_record':saved.imprint,'physical_sources_imported':len(self.originals)}


def _organized_map(container,desired,measurement):
    if not desired:
        return None
    if set(desired)!=set(KNOW_MAP):
        raise Invalid('A spatial evidence set retains the physical image, support, numbers and both axes.')
    contents={}
    for name,digest in desired.items():
        part=_load(container,name,14*1024**2)
        if checksum(part)!=_digest(digest,'Spatial layer'):
            raise Invalid('A received spatial layer failed its exact evidence digest.')
        contents[name]=part
    metadata=table(parse_json(contents['map/spatial.json'],'Physical map metadata'),'Map evidence metadata')
    view=SpatialMap.from_result(measurement,metadata.get('layer'))
    array=decode_array(contents['map/values.npy'],'Spatial support values','f',view.pixels.shape)
    support=decode_supported(contents['map/support.npy'],'Image mask',view.support.shape)
    x=decode_array(contents['map/x_mm.npy'],'Physical axis x','f',view.x.shape)
    y=decode_array(contents['map/y_mm.npy'],'Physical axis y','f',view.y.shape)
    if not all(np.array_equal(a,b) for a,b in zip((array,support,x,y),(view.pixels,view.support,view.x,view.y))):
        raise Invalid('A delivered numerical image does not match the actual saved measurement and support.')
    try:
        with Image.open(BytesIO(contents['map/physical.png'])) as pane:
            if pane.format!='PNG' or pane.size!=(956,742):
                raise Invalid('The viewable raster does not match the native annotated map export.')
            embedded=pane.info.get('momentraster_measurement','').encode()
            if parse_json(embedded,'Actual PNG physical axes')!=metadata:
                raise Invalid('The physical coordinate declaration in the PNG does not match its saved analysis.')
            pane.verify()
    except (UnidentifiedImageError,OSError,ValueError) as error:
        raise Invalid('The saved physical measurement PNG could not be checked.') from error
    return {'supported_native_pixels':int(support.sum()),'actual_image_axes_mm':[x.tolist(),y.tolist()],
            'verified_report_quantity':view.identity,'field_units':view.unit,
            'exact_exported_shape':[len(y),len(x)]}


def _verify_field_seats(container,declared):
    if not isinstance(declared,list) or not 0<=len(declared)<=16:
        raise Invalid('The field-seat evidence list must contain between zero and sixteen originals.')
    checked=[]
    for row in declared:
        entry=table(row,'Field-seat evidence')
        path=entry.get('member_path')
        if not isinstance(path,str) or not FIELD_SEAT_RE.fullmatch(path):
            raise Invalid('A field-seat member must live under field-seat/ with its repository id.')
        payload=_load(container,path,MAX_FIELD_SEAT_BYTES)
        if checksum(payload)!=_digest(entry.get('sha256'),'Field-seat original'):
            raise Invalid('A field-seat original differs from its recorded digest.')
        record=parse_field_seat(payload)
        if record.id!=entry.get('field_seat_id'):
            raise Invalid('The field-seat repository identity does not match its parsed original.')
        checked.append({'field_seat_id':record.id,'kind':record.kind,'side':record.facts['side'],
                        'native_scan_id':record.facts['native_scan_id'],
                        'retained_name':entry.get('retained_name'),'raw':payload})
    return checked


def _verify_return_archives(container,declared):
    if not isinstance(declared,list) or not 0<=len(declared)<=2:
        raise Invalid('At most two same-plate return captures can accompany a measurement bundle.')
    checked=[]
    for row in declared:
        entry=table(row,'Return capture evidence')
        path=entry.get('member_path')
        if not isinstance(path,str) or not RETURN_ORIGINAL_RE.fullmatch(path):
            raise Invalid('A return capture must live under return-originals/ with its repository id.')
        payload=_load(container,path,MAX_ARCHIVE_BYTES)
        report=read(payload)
        if report.content!=_digest(entry.get('sha256'),'Return native original') or report.id!=entry.get('native_archive_id'):
            raise Invalid('The return capture differs from its recorded bundle digest.')
        checked.append({'native_archive_id':report.id,'retained_name':str(entry.get('retained_name')),
                        'visit':report.visit,'raw':payload})
    return checked


def verify_bundle(binary):
    if not 0<len(binary)<=MAX_EXCHANGE_BYTES:
        raise Invalid('Choose a saved physical evidence ZIP up to 93 MiB.')
    try:
        containing=ZipFile(BytesIO(binary),'r')
    except BadZipFile as error:
        raise Invalid('The exchange file must be an exact readable ZIP.') from error
    with containing as container:
        gathered=container.infolist()
        names={x.filename for x in gathered}
        if len(gathered)>33 or len(names)!=len(gathered) or sum(x.file_size for x in gathered)>MAX_EXPANDED_BYTES:
            raise Invalid('Repeated evidence members or excessive expanded physical data.')
        structure=table(parse_json(_load(container,'manifest.json',450_000),'Measurement bundle manifest'),'Measurement evidence manifest')
        if structure.get('archive_version')!='momentraster-measurement/1':
            raise Invalid('Choose a native MomentRaster evidence archive.')
        operation=table(structure.get('physics_request'),'Measured operation settings')
        outcome=table(structure.get('stored_report'),'Actual saved evidence receipt')
        report_bytes=_load(container,RECEIPT_PATH,SAFE_REPORT)
        exact=checksum(report_bytes)
        outcome_id=token(outcome.get('id'),'measurement')
        valid='capture-'+checksum(encode_json(operation)+b'\n'+exact.encode())[:32]
        if exact!=_digest(outcome.get('measurement_sha256'),'Exact result report') or outcome_id!=valid:
            raise Invalid('The physical report cannot be reproduced from these declared report bytes and recipe.')
        if outcome.get('saved') is not True or outcome.get('operation')!=operation.get('operation'):
            raise Invalid('The exchange does not declare the same retained measurement and its source operation.')
        report=table(parse_json(report_bytes,'Native saved physical report',SAFE_REPORT),'Native scientific calculation')
        source_rows=sequence(structure.get('independent_originals'),'Included original sources',1,2)
        anchors=tuple(PacketOriginal.read(container,item,i) for i,item in enumerate(source_rows))
        ids=[item.id for item in anchors]
        if ids!=outcome.get('source_ids') or ids!=[x for x in (operation.get('primary'),operation.get('secondary')) if x]:
            raise Invalid('The exact physical archives do not match the saved request roles.')
        generated=table(structure.get('spatial_products_sha256'),'Exchanged exact spatial report identity')
        field_seats=_verify_field_seats(container,structure.get('field_seat_originals',[]))
        returns=_verify_return_archives(container,structure.get('return_capture_originals',[]))
        extra={row.get('member_path') for row in structure.get('field_seat_originals',[])}|{
            row.get('member_path') for row in structure.get('return_capture_originals',[])}
        expected_names={'manifest.json',RECEIPT_PATH}|{one.file for one in anchors}|set(generated)|extra
        if names!=expected_names:
            raise Invalid('The delivered archive includes undeclared raw or physical report members.')
        science=_organized_map(container,generated,report) if generated else None
    return Packet(checksum(binary),operation,outcome,anchors,science,tuple(field_seats),tuple(returns))
