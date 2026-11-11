import json, sys, collections
order = ['lateral','transit','descend','approach','close','pull','open','backoff','retreat','settle']
def load(p): return json.load(open(p))
def stats(r):
    tr = r['trace']; c = collections.Counter(t['phase'] for t in tr)
    pull = [t for t in tr if t['phase'] == 'pull']
    ev = {e['event']: e for e in r['events']}
    fin = r.get('final_checks') or {}
    out = {'phases': {p: c[p] for p in order}, 'skill_steps': len(tr), 'success': r['success'], 'failure': (r['outcome'] or {}).get('failure'),
           'final_frac': round(r['privileged_after']['opening_fraction'], 4), 'pull_min_pads': min(t['pad_handle_contacts'] for t in pull) if pull else None,
           'pull_steps_no_pad': sum(t['pad_handle_contacts'] == 0 for t in pull), 'slip_events': int('slip' in ev), 'stall_events': int('stall' in ev),
           'grasp_roll': ev.get('grasp_roll', {}).get('chosen'), 'base_drift_mm': round(1000 * fin.get('base_drift_m', float('nan')), 3),
           'max_counter_disp_mm': round(1000 * max(fin.get('counter_displacement_m', {'x': float('nan')}).values()), 3),
           'drawer_obj_inside': fin.get('drawer_obj_inside'), 'gripper_contacts_end': fin.get('gripper_contacts'), 'leaks': r['leaks']}
    if tr and 'joint_margin' in tr[0]:
        out['min_joint_margin_rad'] = {p: round(min(t['joint_margin'] for t in tr if t['phase'] == p), 3) for p in order if c[p]}
        out['min_env_dist_m'] = {p: (lambda v: round(min(v), 4) if v else None)([t['env_dist'] for t in tr if t['phase'] == p and t['env_dist'] is not None]) for p in order if c[p]}
        out['official'] = r['official']; out['track_stats'] = r['track_stats']
    i95 = next((i for i, t in enumerate(tr) if t['frac'] >= 0.95), None)
    out['first_095_skill_step'] = None if i95 is None else i95 + 1
    out['first_095_episode_step'] = None if i95 is None else (tr[i95].get('t_env') or i95 + 1 + 10)
    return out
if __name__ == '__main__':
    for p in sys.argv[1:]: print(p.split('/')[-3], p.split('/')[-1], json.dumps(stats(load(p))))
