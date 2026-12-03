"""Immutable acquisition and measurement retention in a separate local named volume."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
import zlib

from .archive import checksum, encode_json, parse_json, read, zip_members
from .units import Invalid, caption


SOURCE_ID=re.compile(r'induction-[0-9a-f]{24}\Z')
RESULT_ID=re.compile(r'capture-[0-9a-f]{32}\Z')
FIELD_SEAT_ID=re.compile(r'fieldseat-[0-9a-f]{24}\Z')
SAFE_REPORT=20*1024**2
MAX_REPORT_COMPRESSED=16*1024**2
TABLES='''
CREATE TABLE IF NOT EXISTS native_archive(
  identity TEXT PRIMARY KEY, original_hash TEXT NOT NULL UNIQUE, source_name TEXT NOT NULL,
  source_bytes BLOB NOT NULL, fixture TEXT NOT NULL, visit TEXT NOT NULL,
  title TEXT NOT NULL, source_kind TEXT NOT NULL, added_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS measurement(
  identity TEXT PRIMARY KEY, view TEXT NOT NULL,
  primary_input TEXT NOT NULL REFERENCES native_archive(identity),
  return_input TEXT REFERENCES native_archive(identity),
  actual_request BLOB NOT NULL, derived_receipt BLOB NOT NULL, receipt_hash TEXT NOT NULL,
  computed_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS recorded_finding(
  identity TEXT PRIMARY KEY REFERENCES measurement(identity),
  label TEXT NOT NULL, material_note TEXT NOT NULL, saved_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS field_seat_original(
  identity TEXT PRIMARY KEY, kind TEXT NOT NULL, paired_scan_id TEXT NOT NULL,
  side TEXT NOT NULL, source_name TEXT NOT NULL, source_bytes BLOB NOT NULL,
  raw_hash TEXT NOT NULL, added_utc TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS by_native_fixture ON native_archive(fixture,visit);
CREATE INDEX IF NOT EXISTS search_measurement_sources ON measurement(primary_input,view);
CREATE INDEX IF NOT EXISTS field_seat_pairing ON field_seat_original(paired_scan_id,kind,side);
'''


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _native_label(raw):
    name=Path(str(raw).replace('\\','/')).name
    visible=''.join(c for c in name if c.isalnum() or c in '-_ .').strip(' .')
    if not visible:
        visible='original.zip'
    if not visible.lower().endswith(('.zip','.npz')):
        visible=visible+'.zip'
    return (visible[:120]) if len(visible)>124 else visible


def token(value,kind):
    shape=SOURCE_ID if kind=='original' else RESULT_ID
    if not isinstance(value,str) or not shape.fullmatch(value):
        raise Invalid(f'Choose a retained {kind} by its exact repository ID.')
    return value


def _recover_package(archive,expected):
    stream=zlib.decompressobj()
    raw=stream.decompress(archive,SAFE_REPORT+1)
    if not stream.eof or stream.unconsumed_tail or stream.unused_data or len(raw)>SAFE_REPORT:
        raise Invalid('The saved measured bytes exceed the report policy.')
    if checksum(raw)!=expected:
        raise Invalid('The saved measured report does not match its original hash.')
    return raw


@dataclass(frozen=True)
class Finding:
    request: dict
    imprint: dict
    measurement: dict
    raw_report: bytes

    def public(self):
        return {'record':self.imprint,'request':self.request,'measurement':self.measurement}


class Library:
    def __init__(self,path):
        root=Path(path)
        root.mkdir(parents=True,exist_ok=True)
        self.db=root/'momentraster.sqlite3'
        with self.connection() as sql:
            sql.execute('PRAGMA journal_mode=WAL')
            version=int(sql.execute('PRAGMA user_version').fetchone()[0])
            if version not in (0,1):
                raise Invalid('The local library has a newer unknown physical archive version.')
            sql.executescript(TABLES)
            sql.execute('PRAGMA user_version=1')
    @contextmanager
    def connection(self):
        conn=sqlite3.connect(self.db,timeout=28)
        conn.row_factory=sqlite3.Row
        conn.execute('PRAGMA foreign_keys=ON')
        try:
            yield conn
        finally:
            conn.close()

    def health(self):
        with self.connection() as conn:
            native=conn.execute('SELECT COUNT(*) FROM native_archive').fetchone()[0]
            saved=conn.execute('SELECT COUNT(*) FROM recorded_finding').fetchone()[0]
            version=conn.execute('PRAGMA user_version').fetchone()[0]
        return {'retained_originals':int(native),'saved_findings':int(saved),'library_schema':int(version)}

    def ingest(self,filename,source):
        capture=read(source)
        with self.connection() as sql:
            with sql:
                query=sql.execute('INSERT INTO native_archive VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(identity) DO NOTHING',
                                  (capture.id,capture.content,_native_label(filename),sqlite3.Binary(source),
                                   capture.fixture,capture.visit,capture.label,capture.native_kind,_utc()))
                inserted=query.rowcount==1
                kept=sql.execute('SELECT original_hash FROM native_archive WHERE identity=?',(capture.id,)).fetchone()
                if kept is None or kept['original_hash']!=capture.content:
                    raise Invalid('The preserved source identity does not match these electrical acquisition bytes.')
        return capture,inserted

    def originals(self):
        with self.connection() as sql:
            entries=sql.execute('SELECT identity,original_hash,source_name,fixture,visit,title,source_kind,added_utc '
                                'FROM native_archive ORDER BY added_utc DESC,identity LIMIT 100').fetchall()
        return [dict(row) for row in entries]

    def native_bytes(self,identity):
        name=token(identity,'original')
        with self.connection() as sql:
            stored=sql.execute('SELECT source_name,source_bytes,original_hash FROM native_archive WHERE identity=?',(name,)).fetchone()
        if stored is None:
            raise Invalid('The needed native acquisition is missing in the local library.')
        source=bytes(stored['source_bytes'])
        if checksum(source)!=stored['original_hash']:
            raise Invalid('The retained acquisition does not match its exact original checksum.')
        return stored['source_name'],source

    def open_original(self,identity):
        return read(self.native_bytes(identity)[1])

    def ingest_field_seat(self,filename,source):
        from .field_seat import parse_field_seat
        record=parse_field_seat(source)
        digest=checksum(source)
        if record.facts['raw_sha256']!=digest:
            raise Invalid('The retained field-seat original does not match its exact bytes.')
        with self.connection() as sql:
            with sql:
                sql.execute('INSERT INTO field_seat_original VALUES(?,?,?,?,?,?,?,?) '
                            'ON CONFLICT(identity) DO NOTHING',
                            (record.id,record.kind,record.facts['native_scan_id'],record.facts['side'],
                             _native_label(filename),sqlite3.Binary(source),digest,_utc()))
                stored=sql.execute('SELECT raw_hash FROM field_seat_original WHERE identity=?',(record.id,)).fetchone()
                if stored is None or stored['raw_hash']!=digest:
                    raise Invalid('The preserved field-seat identity does not match these original bytes.')
        return record

    def field_seats(self):
        with self.connection() as sql:
            rows=sql.execute('SELECT identity,kind,paired_scan_id,side,source_name,raw_hash,added_utc '
                             'FROM field_seat_original ORDER BY added_utc DESC,identity LIMIT 200').fetchall()
        return [dict(row) for row in rows]

    def open_field_seat(self,identity):
        from .field_seat import parse_field_seat
        if not FIELD_SEAT_ID.fullmatch(identity or ''):
            raise Invalid('Choose a retained field-seat original by its exact repository ID.')
        with self.connection() as sql:
            stored=sql.execute('SELECT source_bytes,raw_hash FROM field_seat_original WHERE identity=?',(identity,)).fetchone()
        if stored is None:
            raise Invalid('The needed field-seat original is missing in the local library.')
        source=bytes(stored['source_bytes'])
        if checksum(source)!=stored['raw_hash']:
            raise Invalid('The retained field-seat original does not match its exact checksum.')
        return parse_field_seat(source)

    def computed(self,request,report):
        raw=encode_json(report)
        if len(raw)>SAFE_REPORT:
            raise Invalid('The scientific record exceeds the saved-report budget. Use a smaller native image or survey region.')
        cooked=zlib.compress(raw,5)
        if len(cooked)>MAX_REPORT_COMPRESSED:
            raise Invalid('The measured evidence could not be safely stored within the local limit.')
        content=checksum(raw)
        requirement=encode_json(request)
        name='capture-'+checksum(requirement+b'\n'+content.encode())[:32]
        with self.connection() as sql:
            with sql:
                sql.execute('INSERT INTO measurement VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(identity) DO NOTHING',
                            (name,request['operation'],request['primary'],request.get('secondary'),requirement,cooked,content,_utc()))
        return self.measurement(name)

    def measurement(self,identity):
        name=token(identity,'measurement')
        with self.connection() as sql:
            stored=sql.execute('SELECT m.*, f.label,f.material_note,f.saved_utc FROM measurement m '
                               'LEFT JOIN recorded_finding f USING(identity) WHERE m.identity=?',(name,)).fetchone()
        if stored is None:
            raise Invalid('The requested physical report is unavailable.')
        digest=stored['receipt_hash']
        raw=_recover_package(stored['derived_receipt'],digest)
        information={'id':name,'operation':stored['view'],'source_ids':[v for v in (stored['primary_input'],stored['return_input']) if v],
                     'measurement_sha256':digest,'computed_utc':stored['computed_utc'],'saved':stored['saved_utc'] is not None,
                     'finding_name':stored['label'],'finding_notes':stored['material_note'],'saved_utc':stored['saved_utc']}
        recipe=parse_json(bytes(stored['actual_request']),'Retained exact reconstruction settings')
        memo=parse_json(raw,'Retained numerical induction record',SAFE_REPORT)
        return Finding(recipe,information,memo,raw)

    def save(self,identity,label,comments):
        name=caption(label,'Physical measurement name',132)
        if not isinstance(comments,str) or len(comments)>1800 or any(ord(x)<32 and x not in '\n\t' for x in comments):
            raise Invalid('Operator observations need ordinary words and up to 1800 characters.')
        key=self.measurement(identity).imprint['id']
        with self.connection() as conn:
            with conn:
                conn.execute('INSERT INTO recorded_finding VALUES(?,?,?,?) ON CONFLICT(identity) DO UPDATE '
                             'SET label=excluded.label,material_note=excluded.material_note',
                             (key,name,comments,_utc()))
        return self.measurement(key)

    def saved(self):
        with self.connection() as sql:
            results=sql.execute('SELECT f.identity,f.label,f.material_note,f.saved_utc,m.view,m.receipt_hash, '
                                'm.primary_input,m.return_input FROM recorded_finding f JOIN measurement m USING(identity) '
                                'ORDER BY f.saved_utc DESC,f.identity LIMIT 120').fetchall()
        return [dict(row) for row in results]

    def package(self,identity,generated=None):
        stored=self.measurement(identity)
        if not stored.imprint['saved']:
            raise Invalid('Save the actual physical result before packaging its immutable originals.')
        data={}
        sources=[]
        for i,token_ in enumerate(stored.imprint['source_ids']):
            name,binary=self.native_bytes(token_)
            path=f'originals/{i+1}-{token_}.zip'
            data[path]=binary
            sources.append({'native_archive_id':token_,'retained_name':name,'member_path':path,'sha256':checksum(binary)})
        return_archives=self._return_capture_ids(stored.request)
        return_sources=[]
        for i,token_ in enumerate(return_archives):
            name,binary=self.native_bytes(token_)
            path=f'return-originals/{i+1}-{token_}.zip'
            data[path]=binary
            return_sources.append({'native_archive_id':token_,'retained_name':name,'member_path':path,'sha256':checksum(binary)})
        seat_ids=self._field_seat_bundle(stored.request)
        seat_sources=[]
        for i,seat_id in enumerate(seat_ids):
            with self.connection() as sql:
                row=sql.execute('SELECT source_bytes,raw_hash,source_name FROM field_seat_original WHERE identity=?',
                                (seat_id,)).fetchone()
            if row is None:
                raise Invalid('A signed field-seat original is no longer retained; rebuild the finding.')
            binary=bytes(row['source_bytes'])
            if checksum(binary)!=row['raw_hash']:
                raise Invalid('The retained field-seat original does not match its exact checksum.')
            path=f'field-seat/{i+1}-{seat_id}.npz'
            data[path]=binary
            seat_sources.append({'field_seat_id':seat_id,'retained_name':row['source_name'],
                                 'member_path':path,'sha256':checksum(binary)})
        generated=dict(generated or {})
        facts={'archive_version':'momentraster-measurement/1','physics_request':stored.request,
               'stored_report':stored.imprint,'independent_originals':sources,
               'return_capture_originals':return_sources,
               'field_seat_originals':seat_sources,
               'spatial_products_sha256':{name:checksum(binary) for name,binary in generated.items()}}
        return zip_members({'manifest.json':encode_json(facts),'measurement.json':stored.raw_report,**data,**generated})

    @staticmethod
    def _return_capture_ids(request):
        ids=[]
        ledger=(request.get('settings') or {}).get('field_seat') or {}
        recheck=ledger.get('return_recheck') if isinstance(ledger,dict) else None
        if isinstance(recheck,dict) and isinstance(recheck.get('secondary'),str):
            token_=recheck['secondary']
            if SOURCE_ID.fullmatch(token_) and token_ not in ids:
                ids.append(token_)
        return ids

    @staticmethod
    def _field_seat_bundle(request):
        seats=[]
        def walk(node):
            if isinstance(node,dict):
                for value in node.values():
                    walk(value)
            elif isinstance(node,list):
                for value in node:
                    walk(value)
            elif isinstance(node,str) and FIELD_SEAT_ID.fullmatch(node) and node not in seats:
                seats.append(node)
        walk(request.get('settings') or {})
        return seats
