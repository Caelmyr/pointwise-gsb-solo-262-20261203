"""Actual physical seat ledger from independent off-axis Hall and service excitation originals.

The native induction map only gives an apparent seat position.  The independent Hall
calibration tracks in this module carry their own real-time clock, stage coordinates,
two-axis raw codes and per-file zero/scale calibration.  The work-card off-axis field
model converts the apparent marker position into a physical interval and converts the
apparent mass into a physical mass over every compatible physical location.

Only one calibration track is locked per shift: a west track can only sign the west
seat and the east seat stays an owed item, and vice versa.  Service excitation pieces
must match the exact native scan, the exact seat and a supported sample inside the
post-excitation work-card window; reversed or unsupported readings are never signed.
"""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

import numpy as np

from .units import Invalid, choice, real

# Work-card constants.
A_MM = 3.60
APPARENT_WINDOW_MM = 0.025
POCKET_WINDOWS = {'west': (-4.35, -2.85), 'east': (2.85, 4.35)}
SEAT_LIMIT_MM = {'west': -3.50, 'east': 3.50}
SEAT_MIN_MASS_MG = {'west': 0.30, 'east': 0.24}
MECHANICAL_COEFFICIENT_BOUND_MT = 0.95
RESIDUAL_VERIFICATION_MT = 0.008
EXCITATION_WINDOW_S = (0.040, 0.075)
EXCITATION_MIN_MT = 0.55
TRACK_SIDE_BY_NAME = ('west', 'east')
PROBE_KIND = 'off-axis-calibration-track'
SERVICE_KIND = 'service-excitation-readback'
MAX_FIELD_SEAT_BYTES = 4 * 1024 ** 2
REQUIRED_PROBE = ('stage_xy_mm', 'raw_adc', 'support', 'native_scan_id',
                  'independent_clock_s', 'offset_code', 'mT_per_code')
REQUIRED_SERVICE = ('native_scan_id', 'physical_pocket', 'service_excitation_trigger_s',
                    'instrument_clock_s', 'hall_adc', 'hall_mT_per_code',
                    'independent_open_zero_adc', 'support')


def field_seat_identity(kind, payload):
    return 'fieldseat-' + sha256(kind.encode() + b'\n' + sha256(payload).digest()).hexdigest()[:24]


def _read_npz(payload):
    try:
        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}
    except (OSError, ValueError, KeyError, EOFError) as error:
        raise Invalid('A field-seat original needs an intact NumPy .npz record.') from error


def _scalar(parts, name):
    value = parts[name]
    if value.ndim != 0:
        raise Invalid(f'Field-seat field {name} must be a single recorded value.')
    return value.item()


def _finite_real_array(parts, name, dimensions):
    value = np.asarray(parts[name])
    if value.ndim not in dimensions or not np.issubdtype(value.dtype, np.floating) or not np.isfinite(value).all():
        raise Invalid(f'Field-seat field {name} must be a finite real array of its declared axes.')
    return value.astype(float)


def parse_field_seat(payload):
    if not 0 < len(payload) <= MAX_FIELD_SEAT_BYTES:
        raise Invalid('Choose a field-seat original no larger than 4 MiB.')
    parts = _read_npz(payload)
    if set(parts) >= set(REQUIRED_PROBE) and 'physical_pocket' not in parts:
        return _parse_probe(parts, payload)
    if set(parts) >= set(REQUIRED_SERVICE):
        return _parse_service(parts, payload)
    raise Invalid('The file is neither an off-axis calibration track nor a service excitation readback.')


def _parse_probe(parts, payload):
    missing = set(REQUIRED_PROBE) - set(parts)
    if missing:
        raise Invalid('The off-axis track is missing: ' + ', '.join(sorted(missing)) + '.')
    scan_id = _scalar(parts, 'native_scan_id')
    if not isinstance(scan_id, str) or not scan_id.startswith('induction-'):
        raise Invalid('The off-axis track must declare its paired native scan id.')
    xy = _finite_real_array(parts, 'stage_xy_mm', (2,))
    if xy.shape[1] != 2 or len(xy) < 3:
        raise Invalid('The off-axis track needs at least three real two-axis stage points.')
    clock = _finite_real_array(parts, 'independent_clock_s', (1,))
    if clock.shape != (len(xy),) or np.any(np.diff(clock) <= 0):
        raise Invalid('The off-axis track needs its own strictly ordered real clock.')
    raw = parts['raw_adc']
    if raw.dtype != np.int16 or raw.shape != xy.shape:
        raise Invalid('The off-axis track keeps signed 16-bit two-axis raw codes aligned to its stage points.')
    support = parts['support']
    if support.dtype != bool or support.shape != xy.shape or not support.all():
        raise Invalid('Every listed off-axis stage point needs measured two-axis original support.')
    offset = _finite_real_array(parts, 'offset_code', (1,))
    scale = _finite_real_array(parts, 'mT_per_code', (1,))
    if offset.shape != (2,) or scale.shape != (2,) or (scale <= 0).any():
        raise Invalid('The off-axis track needs a two-axis code offset and positive mT/code scale.')
    x_unique = np.unique(np.round(xy[:, 0], 9))
    if len(x_unique) != 1:
        raise Invalid('Each calibration track covers one physical seat stage point.')
    stage_x = float(x_unique[0])
    if stage_x < 0:
        side = 'west'
        if not POCKET_WINDOWS['west'][0] <= stage_x <= POCKET_WINDOWS['west'][1]:
            raise Invalid('The west calibration track stage point must lie in its declared seat window.')
    else:
        side = 'east'
        if not POCKET_WINDOWS['east'][0] <= stage_x <= POCKET_WINDOWS['east'][1]:
            raise Invalid('The east calibration track stage point must lie in its declared seat window.')
    identity = field_seat_identity(PROBE_KIND, payload)
    return FieldSeatOriginal(identity, PROBE_KIND, payload, {
        'kind': PROBE_KIND, 'field_seat_id': identity, 'native_scan_id': scan_id, 'side': side,
        'stage_xy_mm': xy, 'raw_adc': raw.astype(np.int16), 'support': support,
        'independent_clock_s': clock, 'offset_code': offset, 'mT_per_code': scale,
        'stage_point_count': len(xy), 'raw_sha256': sha256(payload).hexdigest()})


def _parse_service(parts, payload):
    missing = set(REQUIRED_SERVICE) - set(parts)
    if missing:
        raise Invalid('The service excitation piece is missing: ' + ', '.join(sorted(missing)) + '.')
    scan_id = _scalar(parts, 'native_scan_id')
    if not isinstance(scan_id, str) or not scan_id.startswith('induction-'):
        raise Invalid('The service excitation must declare its paired native scan id.')
    pocket = _scalar(parts, 'physical_pocket')
    pocket = choice(pocket, 'Service excitation physical pocket', TRACK_SIDE_BY_NAME)
    trigger = real(_scalar(parts, 'service_excitation_trigger_s'),
                   'Service excitation trigger time in s', 0., 9.5e8)
    clock = _finite_real_array(parts, 'instrument_clock_s', (1,))
    raw = parts['hall_adc']
    if raw.dtype != np.int16 or raw.shape != clock.shape or len(raw) < 4:
        raise Invalid('The service excitation keeps its own signed Hall codes on its own clock.')
    zero = parts['independent_open_zero_adc']
    if zero.dtype != np.int16 or zero.shape != clock.shape:
        raise Invalid('The service excitation needs its independent open-fixture zero codes.')
    support = parts['support']
    if support.dtype != bool or support.shape != clock.shape:
        raise Invalid('The service excitation needs its original binary support mask.')
    scale = float(_scalar(parts, 'hall_mT_per_code'))
    if not 1e-8 < scale <= 30.:
        raise Invalid('The service excitation needs a positive measured Hall mT/code scale.')
    if np.any(np.diff(clock) <= 0):
        raise Invalid('The service excitation clock must keep its measured order.')
    identity = field_seat_identity(SERVICE_KIND, payload)
    return FieldSeatOriginal(identity, SERVICE_KIND, payload, {
        'kind': SERVICE_KIND, 'field_seat_id': identity, 'native_scan_id': scan_id, 'side': pocket,
        'service_excitation_trigger_s': trigger, 'instrument_clock_s': clock,
        'hall_adc': raw.astype(np.int16), 'independent_open_zero_adc': zero.astype(np.int16),
        'support': support, 'hall_mT_per_code': scale,
        'window_supported_count': 0, 'raw_sha256': sha256(payload).hexdigest()})


@dataclass(frozen=True)
class FieldSeatOriginal:
    id: str
    kind: str
    payload: bytes
    facts: dict

    def public(self):
        out = dict(self.facts)
        for name in ('stage_xy_mm', 'raw_adc', 'support', 'independent_clock_s',
                     'offset_code', 'mT_per_code', 'instrument_clock_s', 'hall_adc',
                     'independent_open_zero_adc'):
            if name in out:
                out[name] = np.asarray(out[name]).tolist()
        return out


def _f_west(x, x0):
    r = x / A_MM
    r0 = x0 / A_MM
    return ((r - r0) / (1 + r0)) ** 2 * (1 - r) / 2


def _f_east(x, x0):
    r = x / A_MM
    r0 = x0 / A_MM
    return ((r - r0) / (1 - r0)) ** 2 * (1 + r) / 2


def _apparent_x(physical_x, b_west, b_east, x0, g_xx):
    return physical_x + (b_west * _f_west(physical_x, x0)
                         + b_east * _f_east(physical_x, x0)) / g_xx


def off_axis_residuals(track, gradient):
    """Calibrate raw codes to real field and subtract the surveyed G·[x,y] term."""
    facts = track.facts
    field = (facts['raw_adc'].astype(float) - facts['offset_code']) * facts['mT_per_code']
    ideal = facts['stage_xy_mm'] @ np.asarray(gradient).T
    residual = field - ideal
    return field, residual


def _coefficient_intervals(side, residual_x):
    observed = float(np.mean(residual_x))
    spread = float(np.std(residual_x, ddof=0)) if len(residual_x) > 1 else 0.0
    own_lo = max(observed - RESIDUAL_VERIFICATION_MT, -MECHANICAL_COEFFICIENT_BOUND_MT)
    own_hi = min(observed + RESIDUAL_VERIFICATION_MT, MECHANICAL_COEFFICIENT_BOUND_MT)
    mechanical = (-MECHANICAL_COEFFICIENT_BOUND_MT, MECHANICAL_COEFFICIENT_BOUND_MT)
    if side == 'west':
        return observed, spread, (own_lo, own_hi), mechanical
    return observed, spread, mechanical, (own_lo, own_hi)


def _physical_interval(side, b_west_int, b_east_int, x0, g_xx, target_apparent):
    window = POCKET_WINDOWS[side]
    grid = np.linspace(window[0], window[1], 120001)
    corners = np.asarray([(bw, be) for bw in b_west_int for be in b_east_int])
    values = np.column_stack([_apparent_x(grid, bw, be, x0, g_xx) for bw, be in corners])
    lo, hi = values.min(axis=1), values.max(axis=1)
    feasible = (lo <= target_apparent + APPARENT_WINDOW_MM) & (hi >= target_apparent - APPARENT_WINDOW_MM)
    physical = grid[feasible]
    touches_edge = bool(len(physical) and (
        abs(physical.min() - window[0]) < 2e-5 or abs(physical.max() - window[1]) < 2e-5))
    return physical, touches_edge


def _receiver_sensitivity_ratio(x_apparent, physical_x, native):
    """Normal receive sensitivity s(x), averaged over the native receiver coils."""
    def sensitivity(x):
        total = 0.0
        for coil in native.receivers:
            center = np.asarray(coil.position_mm)
            radius = coil.sensitivity_width_mm
            total += (1 + float(np.sum((np.asarray((x, 0.0)) - center) ** 2)) / radius ** 2) ** -1.5
        return total / len(native.receivers)
    return sensitivity(x_apparent) / np.asarray([sensitivity(float(x)) for x in physical_x])


def evaluate_seat(side, track, apparent, native):
    """Resolve one physical seat from the single locked calibration track."""
    if track.kind != PROBE_KIND or track.facts['side'] != side:
        raise Invalid(f'The {side} seat needs the matching {side} off-axis calibration track.')
    if track.facts['native_scan_id'] != native.id:
        raise Invalid('The calibration track native_scan_id does not pair with the current capture.')
    gradient = np.asarray(native.hall.gradient)
    field, residual = off_axis_residuals(track, gradient)
    observed, spread, b_west_int, b_east_int = _coefficient_intervals(side, residual[:, 0])
    x0 = float(native.hall.field_zero_mm[0])
    g_xx = float(gradient[0, 0])
    target = apparent['apparent_x_mm']
    expected_sign = -1.0 if side == 'west' else 1.0
    if abs(target - expected_sign * A_MM) > APPARENT_WINDOW_MM + 0.20:
        raise Invalid('The apparent marker position is outside the work-card seat region.')
    physical, edge = _physical_interval(side, b_west_int, b_east_int, x0, g_xx, target)
    readings = [{
        'independent_clock_s': float(track.facts['independent_clock_s'][i]),
        'stage_xy_mm': [float(v) for v in track.facts['stage_xy_mm'][i]],
        'raw_adc_xy': [int(v) for v in track.facts['raw_adc'][i]],
        'calibrated_field_mT_xy': [float(v) for v in field[i]],
        'off_axis_x_residual_mT': float(residual[i, 0]),
    } for i in range(len(field))]
    result = {
        'seat': side, 'status': 'pending-window-infeasible',
        'apparent_working_window_mm': [target - APPARENT_WINDOW_MM, target + APPARENT_WINDOW_MM],
        'observed_off_axis_residual_mean_mT': observed,
        'observed_off_axis_residual_sample_std_mT': spread,
        'residual_verification_bound_mT': RESIDUAL_VERIFICATION_MT,
        'b_west_interval_mT': list(b_west_int), 'b_east_interval_mT': list(b_east_int),
        'unmeasured_coefficient_kept_mechanical_bound_mT': MECHANICAL_COEFFICIENT_BOUND_MT,
        'raw_track_readings': readings, 'supporting_track_id': track.id,
        'pocket_solve_window_mm': list(POCKET_WINDOWS[side]),
    }
    if not len(physical):
        result['decision_reason'] = 'No physical location in the seat window reproduces the apparent position under the allowed coefficient bounds.'
        return result
    ratio = _receiver_sensitivity_ratio(target, physical, native)
    physical_mass = apparent['apparent_mass_mg'] * ratio
    x_lo, x_hi = float(physical.min()), float(physical.max())
    limit = SEAT_LIMIT_MM[side]
    x_pass = (x_hi <= limit) if side == 'west' else (x_lo >= limit)
    min_mass = SEAT_MIN_MASS_MG[side]
    mass_pass = bool(physical_mass.min() >= min_mass)
    result.update({
        'physical_x_interval_mm': [x_lo, x_hi], 'physical_interval_touches_window_edge': edge,
        'seat_position_limit_mm': limit, 'seat_position_qualified': bool(x_pass),
        'apparent_mass_mg': float(apparent['apparent_mass_mg']),
        'physical_mass_interval_mg': [float(physical_mass.min()), float(physical_mass.max())],
        'sensitivity_ratio_apparent_over_physical': [float(ratio.min()), float(ratio.max())],
        'minimum_physical_mass_mg': min_mass, 'physical_mass_qualified': mass_pass,
        'status': 'signed' if x_pass and mass_pass else 'rejected-cross-boundary-or-under-mass',
    })
    return result


def evaluate_excitation(piece, native, side):
    """Read the signed service field in the post-trigger work-card window."""
    if piece is None:
        return {'seat': side, 'status': 'pending-missing-service-piece',
                'decision_reason': 'No service excitation original was retained for this shift.'}
    if piece.kind != SERVICE_KIND or piece.facts['side'] != side:
        raise Invalid(f'The {side} seat needs its own {side} service excitation readback.')
    if piece.facts['native_scan_id'] != native.id:
        return {'seat': side, 'status': 'pending-wrong-scan',
                'matched_native_scan_id': native.id, 'piece_native_scan_id': piece.facts['native_scan_id'],
                'decision_reason': 'The excitation piece belongs to a different native scan and cannot sign this capture.'}
    facts = piece.facts
    clock = facts['instrument_clock_s']
    delay = clock - facts['service_excitation_trigger_s']
    in_window = (delay >= EXCITATION_WINDOW_S[0]) & (delay <= EXCITATION_WINDOW_S[1]) & facts['support']
    zero_codes = facts['independent_open_zero_adc'][facts['support']].astype(float)
    zero_mean = float(zero_codes.mean())
    samples = [{
        'instrument_clock_s': float(clock[i]), 'seconds_after_trigger': float(delay[i]),
        'hall_adc': int(facts['hall_adc'][i]), 'inside_work_window': bool(in_window[i]),
        'original_support': bool(facts['support'][i]),
    } for i in range(len(clock))]
    base = {
        'seat': side, 'service_piece_id': piece.id,
        'native_scan_id': facts['native_scan_id'],
        'trigger_s': facts['service_excitation_trigger_s'],
        'work_window_after_trigger_s': list(EXCITATION_WINDOW_S),
        'independent_open_zero_mean_code': zero_mean,
        'independent_open_zero_codes': [int(v) for v in zero_codes],
        'mT_per_code': facts['hall_mT_per_code'],
        'window_supported_samples': int(in_window.sum()),
        'window_samples': samples,
    }
    if not in_window.any():
        return base | {'status': 'pending-no-window-support',
                       'decision_reason': 'No supported Hall code lies inside the post-excitation work-card window.'}
    window_field = (facts['hall_adc'][in_window].astype(float) - zero_mean) * facts['hall_mT_per_code']
    signed_field = float(window_field.mean())
    qualified = signed_field >= EXCITATION_MIN_MT
    base.update({
        'signed_window_field_mT': signed_field,
        'window_field_per_sample_mT': [float(v) for v in window_field],
        'required_signed_field_mT': EXCITATION_MIN_MT,
        'status': 'signed' if qualified else 'rejected-reversed-or-below-requirement',
        'field_direction_qualified': qualified,
        'decision_reason': None if qualified else
        ('The measured service field is negative; the marker field direction is reversed.' if signed_field < 0
         else 'The measured positive service field is below the required +0.55 mT.'),
    })
    return base
