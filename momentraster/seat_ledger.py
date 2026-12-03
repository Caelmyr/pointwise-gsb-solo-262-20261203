"""Seat-ledger orchestration: apparent map, off-axis physical recovery, return and excitation.

A shift request names the single locked calibration track, optionally the opposite track
for a same-plate comparison, and per-seat service excitation pieces.  The apparent seat
position and mass come from the normal nonnegative native waveform inversion; the physical
intervals come only from the locked track's independent Hall raw codes.
"""

import numpy as np

from .field_seat import POCKET_WINDOWS, evaluate_excitation, evaluate_seat
from .inventory import FitOptions, compile_band, invert
from .library import FIELD_SEAT_ID
from .return_check import independent
from .units import Invalid, choice, real, setting_fields

SEAT_LEDGER_GRID = {'width': 34, 'height': 13, 'extents_mm': [-4.5, 4.5, -1.3, 1.3]}
SIDES = ('west', 'east')
LEDGER_FIELDS = ('locked_track', 'compare_other_track', 'band_hz',
                 'west_track', 'east_track', 'service_pieces', 'return_recheck')


def ledger_options(raw=None):
    fields = setting_fields(raw, LEDGER_FIELDS, 'Actual physical seat ledger')
    locked = choice(fields.get('locked_track'), 'The single calibration track locked this shift', SIDES)
    compare = fields.get('compare_other_track', False)
    if not isinstance(compare, bool):
        raise Invalid('Choose whether the opposite calibration track is compared without signing.')
    band_hz = real(fields.get('band_hz', 1700.), 'Seat ledger drive frequency in Hz', 5., 120000.)
    tokens = {}
    for side in SIDES:
        value = fields.get(side + '_track')
        if value is None or value == '':
            if side == locked or (compare and side != locked):
                raise Invalid(f'The {side} calibration track original is required but was not retained.')
            continue
        if not isinstance(value, str) or not FIELD_SEAT_ID.fullmatch(value):
            raise Invalid(f'Select a retained off-axis calibration track for the {side} seat.')
        tokens[side] = value
    pieces = setting_fields(fields.get('service_pieces', {}), SIDES, 'Per-seat service excitation originals')
    for side, value in pieces.items():
        if value == '':
            continue
        if not isinstance(value, str) or not FIELD_SEAT_ID.fullmatch(value):
            raise Invalid(f'Select a retained service excitation original for the {side} seat, or leave it pending.')
    return {'locked_track': locked, 'compare_other_track': compare, 'band_hz': band_hz,
            'track_tokens': tokens, 'service_pieces': pieces,
            'return_recheck': fields.get('return_recheck')}


def _band_index(native, hz):
    matches = [i for i, drive in enumerate(native.drives) if abs(drive.hz - hz) <= max(hz * 1e-8, 1e-7)]
    if len(matches) != 1:
        raise Invalid(f'The native capture has no single drive at the requested {hz:g} Hz.')
    return matches[0]


def apparent_seat_map(native, band_index):
    """Run the normal nonnegative inversion and read the apparent marker at each seat."""
    fit = FitOptions.read(dict(SEAT_LEDGER_GRID, material_ids=[native.tracers[0].id]))
    model = compile_band(native, band_index, fit)
    matrix, signal = model.design
    run = invert(matrix, signal, model.grid, len(model.materials), fit)
    grid = model.grid
    image = run.values.reshape(grid.shape)
    support = run.coefficients_supported.reshape(grid.shape)
    seats = {}
    for side in SIDES:
        cols = np.flatnonzero((grid.x > POCKET_WINDOWS[side][0]) & (grid.x < POCKET_WINDOWS[side][1]))
        if not len(cols):
            raise Invalid(f'The inversion grid does not cover the {side} physical seat window.')
        region = image[:, cols]
        mass = float(region.sum())
        if mass <= 0.:
            raise Invalid(f'The apparent mass map has no nonnegative {side} marker mass to localize.')
        apparent_x = float((region * grid.x[cols][None, :]).sum() / mass)
        peak = np.unravel_index(np.argmax(region), region.shape)
        seats[side] = {
            'apparent_x_mm': apparent_x,
            'apparent_mass_mg': mass,
            'peak_cell_x_mm': float(grid.x[cols[peak[1]]]),
            'peak_cell_y_mm': float(grid.y[peak[0]]),
            'peak_cell_mass_mg': float(region[peak]),
            'contributing_cell_count': int((region > 0).sum()),
        }
    return seats, fit.public(), grid, image, support


def _load_track(repository, token_id, side, native):
    track = repository.open_field_seat(token_id)
    if track.kind != 'off-axis-calibration-track' or track.facts['side'] != side:
        raise Invalid(f'The retained field-seat original is not a {side} off-axis calibration track.')
    if track.facts['native_scan_id'] != native.id:
        raise Invalid(f'The {side} calibration track native_scan_id does not pair with the current capture.')
    return track


def _track_comparison(repository, native, apparent, options):
    rows = {}
    for side in SIDES:
        token_id = options['track_tokens'].get(side)
        if token_id is None:
            rows[side] = {'seat': side, 'available': False,
                          'reason': f'No {side} calibration track was retained for the same-plate comparison.'}
            continue
        track = _load_track(repository, token_id, side, native)
        rows[side] = {'seat': side, 'available': True, 'field_seat_id': track.id,
                      'evaluation': evaluate_seat(side, track, apparent[side], native)}
    locked = options['locked_track']
    locked_ok = rows[locked]['available'] and rows[locked]['evaluation']['status'] == 'signed'
    return {'both_tracks_evaluated_separately': rows, 'adopted_for_signing': locked,
            'locked_track_qualifies': bool(locked_ok),
            'note': 'The comparison is computed from each track alone. The opposite track never signs the locked shift.'}


def _shift_scope(ledger, service, locked, return_recheck=None):
    signed, owed, rejected = [], [], []
    for side in SIDES:
        seat = ledger[side]
        excitation = service[side]
        if seat['status'] == 'signed':
            if excitation['status'] == 'signed':
                signed.append(side)
            elif excitation['status'].startswith('rejected'):
                rejected.append({'seat': side, 'reason': excitation['status']})
            else:
                owed.append({'seat': side, 'reason': excitation['status']})
        elif seat['status'].startswith('rejected'):
            rejected.append({'seat': side, 'reason': seat['status']})
        else:
            owed.append({'seat': side, 'reason': seat['status']})
    return {'locked_track': locked, 'fully_signed_seats': signed,
            'pending_owed_items': owed, 'rejected_items': rejected,
            'return_recheck_status': None if return_recheck is None else return_recheck['status'],
            'rule': 'One shift locks one calibration track; the opposite seat stays owed until its own track and excitation are retained.'}


def _parse_return_recheck(raw, repository, native, options):
    if raw is None:
        return None
    fields = setting_fields(raw, ('secondary', 'west_track', 'east_track',
                                  'service_pieces', 'mass_difference_limit_mg'),
                            'Same-plate independent return recheck')
    from .library import token
    secondary_id = token(fields.get('secondary'), 'original')
    returned = repository.open_original(secondary_id)
    independent(native, returned)
    tracks = {}
    for side in SIDES:
        value = fields.get(side + '_track')
        if value is None or value == '':
            continue
        if not isinstance(value, str) or not FIELD_SEAT_ID.fullmatch(value):
            raise Invalid(f'Select a retained return calibration track for the {side} seat.')
        tracks[side] = value
    pieces = setting_fields(fields.get('service_pieces', {}), SIDES,
                            'Return per-seat service excitation originals')
    for side, value in pieces.items():
        if value == '':
            continue
        if not isinstance(value, str) or not FIELD_SEAT_ID.fullmatch(value):
            raise Invalid(f'Select a retained return service excitation original for the {side} seat.')
    from .units import real as _real
    mass_limit = _real(fields.get('mass_difference_limit_mg', 0.07),
                       'Maximum apparent return mass difference in mg', 0.002, 100.)
    return {'returned': returned, 'tracks': tracks, 'service_pieces': pieces,
            'mass_limit': mass_limit, 'secondary_id': secondary_id}


def _return_recheck(repository, native, options, first_apparent):
    plan = _parse_return_recheck(options.get('return_recheck'), repository, native, options)
    if plan is None:
        return None
    returned = plan['returned']
    return_band = _band_index(returned, options['band_hz'])
    return_apparent, _, _, _, _ = apparent_seat_map(returned, return_band)
    seat_rows = {}
    for side in SIDES:
        first = first_apparent[side]
        again = return_apparent[side]
        dx = again['apparent_x_mm'] - first['apparent_x_mm']
        dm = again['apparent_mass_mg'] - first['apparent_mass_mg']
        nominal = -3.60 if side == 'west' else 3.60
        position_ok = abs(dx) <= 0.025 and abs(again['apparent_x_mm'] - nominal) <= 0.025
        mass_ok = abs(dm) <= plan['mass_limit']
        row = {'seat': side,
               'first_apparent_x_mm': first['apparent_x_mm'],
               'return_apparent_x_mm': again['apparent_x_mm'],
               'apparent_x_difference_mm': dx,
               'first_apparent_mass_mg': first['apparent_mass_mg'],
               'return_apparent_mass_mg': again['apparent_mass_mg'],
               'apparent_mass_difference_mg': dm,
               'apparent_position_qualified': bool(position_ok),
               'apparent_mass_qualified': bool(mass_ok),
               'return_peak_cell_mm': [again['peak_cell_x_mm'], again['peak_cell_y_mm']]}
        token_id = plan['tracks'].get(side)
        if token_id is not None:
            track = repository.open_field_seat(token_id)
            if track.kind != 'off-axis-calibration-track' or track.facts['side'] != side:
                raise Invalid(f'The return {side} original is not a {side} calibration track.')
            if track.facts['native_scan_id'] != returned.id:
                raise Invalid(f'The return {side} track does not pair with the return capture scan id.')
            row['physical_recheck'] = evaluate_seat(side, track, again, returned)
        else:
            row['physical_recheck'] = {'seat': side, 'status': 'pending-no-return-track',
                                       'decision_reason': 'No return calibration track was retained; apparent values alone cannot sign the physical seat.'}
        service_token = plan['service_pieces'].get(side)
        piece = repository.open_field_seat(service_token) if service_token else None
        row['service_excitation_recheck'] = evaluate_excitation(piece, returned, side)
        physical_ok = row['physical_recheck']['status'] == 'signed'
        excitation_ok = row['service_excitation_recheck']['status'] == 'signed'
        row['return_seat_qualified'] = bool(position_ok and mass_ok and physical_ok and excitation_ok)
        seat_rows[side] = row
    qualified = all(row['return_seat_qualified'] for row in seat_rows.values())
    return {'return_capture_id': returned.id, 'return_visit': returned.visit,
            'return_band_hz': returned.drives[return_band].hz,
            'mass_difference_limit_mg': plan['mass_limit'],
            'per_seat_recheck': seat_rows,
            'same_plate_independence_checks': {
                'different_visit': native.visit != returned.visit,
                'same_fixture': native.fixture == returned.fixture,
                'same_datum': native.datum == returned.datum,
                'independent_receiver_words': not np.array_equal(
                    native.parts['receiver_adc'], returned.parts['receiver_adc'])},
            'status': 'return recheck qualified' if qualified else 'return recheck has pending or rejected items'}


def build_seat_ledger(repository, native, settings):
    options = ledger_options(settings.get('field_seat'))
    band_index = _band_index(native, options['band_hz'])
    apparent, fit_public, grid, image, support = apparent_seat_map(native, band_index)
    locked = options['locked_track']
    other = 'east' if locked == 'west' else 'west'

    ledger = {}
    locked_track = _load_track(repository, options['track_tokens'][locked], locked, native)
    ledger[locked] = evaluate_seat(locked, locked_track, apparent[locked], native)
    ledger[other] = {
        'seat': other, 'status': 'pending-owed-other-track',
        'apparent_working_window_mm': [apparent[other]['apparent_x_mm'] - 0.025,
                                       apparent[other]['apparent_x_mm'] + 0.025],
        'decision_reason': f'Only the {locked} calibration track is locked this shift; the {other} track raw '
                           f'codes are not used and the {other} seat cannot be signed from the current evidence.',
    }

    comparison = _track_comparison(repository, native, apparent, options) if options['compare_other_track'] else None

    service = {}
    for side in SIDES:
        token_id = options['service_pieces'].get(side)
        piece = repository.open_field_seat(token_id) if token_id else None
        service[side] = evaluate_excitation(piece, native, side)

    return_recheck = _return_recheck(repository, native, options, apparent)

    return {
        'seat_ledger_model': {
            'basis': 'Work-card off-axis field model q(x)=bW fW(x)+bE fE(x); apparent position = physical + inv(G)[q(x),0].',
            'a_mm': 3.60, 'hall_stage_zero_x_mm': float(native.hall.field_zero_mm[0]),
            'gradient_mT_per_mm': np.asarray(native.hall.gradient).tolist(),
            'apparent_working_window_half_width_mm': 0.025,
            'mechanical_coefficient_bound_mT': 0.95,
            'residual_verification_bound_mT': 0.008,
        },
        'locked_calibration_track': locked,
        'opposite_track_owed': other,
        'apparent_seat_measurements': apparent,
        'apparent_reconstruction': fit_public,
        'physical_seat_ledger': ledger,
        'track_comparison': comparison,
        'service_excitation': service,
        'same_plate_return_recheck': return_recheck,
        'shift_signable_scope': _shift_scope(ledger, service, locked, return_recheck),
        'retained_field_seat_ids': {'tracks': options['track_tokens'],
                                    'service_pieces': options['service_pieces']},
        'seat_ledger_image': {
            'x_mm': grid.x.tolist(), 'y_mm': grid.y.tolist(), 'shape': list(grid.shape),
            'image': image.tolist(), 'support': support.tolist(),
            'unit': 'apparent mg per surveyed image cell',
        },
    }
