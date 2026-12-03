"""Local web entry for measured induction images and their exact evidence."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import BoundedSemaphore
import os

from flask import Flask, jsonify, request, send_file
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from momentraster_examples.fixture import EXAMPLES, archive as teaching

from . import VERSION
from .archive import MAX_ARCHIVE_BYTES, encode_json
from .exchange import MAX_EXCHANGE_BYTES, verify_bundle
from .library import Library
from .map_bundle import SpatialMap, csv_bytes, png, products
from .operations import execute, tool_catalog
from .units import Invalid, table


APP=Path(__file__).resolve().parent.parent
SAFE_CONCURRENT=BoundedSemaphore(2)
ISOLATION="default-src 'self'; object-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"


@lru_cache(maxsize=8)
def example_original(case):
    return teaching(case)


def controls():
    if request.mimetype!='application/json':
        raise Invalid('Use a locally encoded JSON operation request.')
    output=table(request.get_json(),'Actual workbench request')
    if len(encode_json(output))>44_000:
        raise Invalid('The local operation settings are too large.')
    return output


def down(payload,kind,filename):
    return send_file(BytesIO(payload),mimetype=kind,download_name=filename,as_attachment=True,max_age=0)


def workload(task):
    if not SAFE_CONCURRENT.acquire(blocking=False):
        return jsonify({'error':'The local receivers are still calculating. Try again when a calculation finishes.'}),429
    try:
        return jsonify(task())
    finally:
        SAFE_CONCURRENT.release()


def create_app(root=None):
    app=Flask('momentraster',static_folder=APP/'static',static_url_path='/static')
    app.config['MAX_CONTENT_LENGTH']=MAX_EXCHANGE_BYTES+250_000
    app.config['JSON_SORT_KEYS']=False
    app.json.sort_keys=False
    store=Library(root or os.environ.get('MOMENTRASTER_DATA',str(APP/'.data')))
    app.config['measurement_library']=store

    @app.after_request
    def headers(reply):
        reply.headers.update({'Content-Security-Policy':ISOLATION,'Referrer-Policy':'no-referrer','X-Content-Type-Options':'nosniff'})
        if request.path.startswith('/api/') or request.path=='/health':
            reply.headers['Cache-Control']='no-store'
        return reply

    @app.errorhandler(Invalid)
    def unreliable(error):
        return jsonify({'error':str(error),'kind':'physical source or options'}),422

    @app.errorhandler(BadRequest)
    def bad_request(error):
        return jsonify({'error':'The local workbench request has invalid encoding.'}),400

    @app.errorhandler(RequestEntityTooLarge)
    def excessive(error):
        return jsonify({'error':'The local workbench cannot accept this large a transfer.'}),413

    @app.get('/')
    @app.get('/retained/<identity>')
    def front(identity=None):
        return send_file(APP/'static'/'index.html',conditional=True,max_age=0)

    @app.get('/health')
    def health():
        return jsonify({'service':'MomentRaster','local':True,'status':'healthy','version':VERSION}|store.health())

    @app.get('/api/desk')
    def setup():
        return jsonify({'product':'MomentRaster','view_version':VERSION,'views':tool_catalog(),
                        'examples':[{'key':n,'title':caption,'origin':'independent procedural teaching original'} for n,caption in EXAMPLES.items()],
                        'native_upload_bytes':MAX_ARCHIVE_BYTES,'exchange_upload_bytes':MAX_EXCHANGE_BYTES})

    @app.get('/api/originals')
    def sources():
        return jsonify({'sources':store.originals()})

    @app.post('/api/originals')
    def source_import():
        raw=request.files.get('source')
        if raw is None or not raw.filename:
            raise Invalid('Choose one exact native magnetic induction ZIP.')
        data=raw.stream.read(MAX_ARCHIVE_BYTES+1)
        kept,fresh=store.ingest(raw.filename,data)
        return jsonify({'source':kept.public(),'stored_new':fresh}),201 if fresh else 200

    @app.post('/api/examples/<case>')
    def fabricated(case):
        if case not in EXAMPLES:
            raise Invalid('Select an offered inert procedural example.')
        kept,fresh=store.ingest(case+'.zip',example_original(case))
        return jsonify({'source':kept.public(),'stored_new':fresh}),201 if fresh else 200

    @app.get('/api/originals/<identity>')
    def native(identity):
        return jsonify(store.open_original(identity).public())

    @app.get('/api/originals/<identity>/original.zip')
    def original_download(identity):
        filename,raw=store.native_bytes(identity)
        return down(raw,'application/zip',filename)

    @app.get('/api/field-seats')
    def field_seat_list():
        return jsonify({'field_seats':store.field_seats()})

    @app.post('/api/field-seats')
    def field_seat_import():
        raw=request.files.get('source')
        if raw is None or not raw.filename:
            raise Invalid('Choose one independent Hall calibration track or service excitation .npz original.')
        data=raw.stream.read(4*1024**2+1)
        kept=store.ingest_field_seat(raw.filename,data)
        return jsonify({'field_seat':kept.public()}),201

    @app.post('/api/measure')
    def observe():
        chosen=controls()
        return workload(lambda:execute(store,chosen).public())

    @app.get('/api/findings')
    def list_findings():
        return jsonify({'findings':store.saved()})

    @app.get('/api/findings/<identity>')
    def measure_read(identity):
        return jsonify(store.measurement(identity).public())

    @app.post('/api/findings/<identity>/save')
    def remember(identity):
        values=controls()
        if set(values)-{'name','notes'}:
            raise Invalid('Only the physical result name and notes may be changed on save.')
        return jsonify(store.save(identity,values.get('name'),values.get('notes','')).public())

    @app.post('/api/findings/<identity>/recalculate')
    def recalculate(identity):
        original=store.measurement(identity)
        if not original.imprint['saved']:
            raise Invalid('Save the physical measurement before recomputing its exact recipe.')
        def run():
            replay=execute(store,original.request)
            observed=original.imprint['measurement_sha256']
            measured=replay.imprint['measurement_sha256']
            return replay.public()|{'verification':{'retained_digest':observed,'new_digest':measured,'identical':observed==measured,
                                                      'source_ids':replay.imprint['source_ids']}}
        return workload(run)

    @app.get('/api/findings/<identity>/measurement.json')
    def json_download(identity):
        outcome=store.measurement(identity)
        return down(outcome.raw_report,'application/json',identity+'.json')

    @app.get('/api/findings/<identity>/map.<kind>')
    def numerical_map(identity,kind):
        details=store.measurement(identity)
        field=SpatialMap.from_result(details.measurement,request.args.get('layer'))
        if kind=='png':
            return down(png(field),'image/png',identity+'.png')
        if kind=='csv':
            return down(csv_bytes(field),'text/csv; charset=utf-8',identity+'.csv')
        raise Invalid('Choose either the numerical coordinate CSV or annotated image PNG.')

    @app.get('/api/findings/<identity>/evidence.zip')
    def download_evidence(identity):
        record=store.measurement(identity)
        field=request.args.get('layer')
        saved={}
        try:
            saved=products(SpatialMap.from_result(record.measurement,field))
        except Invalid:
            if field is not None:
                raise
        raw=store.package(identity,saved)
        return down(raw,'application/zip',identity+'-evidence.zip')

    @app.post('/api/bundles/verify')
    def incoming_bundle():
        source=request.files.get('bundle')
        if source is None or not source.filename:
            raise Invalid('Choose an exact saved measurement evidence ZIP.')
        report=verify_bundle(source.stream.read(MAX_EXCHANGE_BYTES+1))
        if request.form.get('restore')=='yes':
            return workload(lambda:report.public()|{'restore':report.restore(store)})
        return jsonify(report.public())

    return app


if __name__=='__main__':
    create_app().run(host='0.0.0.0',port=int(os.environ.get('MOMENTRASTER_PORT','8080')),debug=False,threaded=True)
