"""Exercise definitions (clinician-editable): primary angle drives repetitions; secondary
angles are supporting joints; compensation angles should not move more than in the reference.
pol = -1 when the rest position is the HIGH end of the primary angle (e.g. sit-to-stand).
side = 'b' averages left and right (bilateral exercises); otherwise the more active side is used."""

C = dict
EXERCISES = {
    # UI-PRMD (Vicon)
    'u_deep_squat':   C(primary='knee_flex', secondary=['hip_flex'], comp=['trunk_tilt'], side='b'),
    'u_hurdle_step':  C(primary='hip_flex', secondary=['knee_flex'], comp=['trunk_tilt', 'contra_knee_flex']),
    'u_inline_lunge': C(primary='knee_flex', secondary=['hip_flex'], comp=['trunk_tilt']),
    'u_side_lunge':   C(primary='knee_flex', secondary=['hip_flex'], comp=['contra_knee_flex']),
    'u_sit_to_stand': C(primary='knee_flex', secondary=['hip_flex'], comp=['trunk_tilt'], side='b', pol=-1),
    'u_aslr':         C(primary='hip_flex', secondary=['knee_flex'], comp=['contra_knee_flex', 'trunk_flex']),
    'u_sh_abduction': C(primary='shoulder_elev', secondary=['elbow_flex'], comp=['trunk_tilt']),
    'u_sh_extension': C(primary='shoulder_elev', secondary=['elbow_flex'], comp=['trunk_flex']),
    'u_sh_rotation':  C(primary='forearm_vert', secondary=['shoulder_elev'], comp=['trunk_tilt']),
    'u_sh_scaption':  C(primary='shoulder_elev', secondary=['elbow_flex'], comp=['trunk_tilt']),
    # KIMORE (Kinect v2)
    'k_arm_lift':     C(primary='shoulder_elev', secondary=['elbow_flex'], comp=['trunk_flex'], side='b'),
    'k_trunk_tilt':   C(primary='trunk_tilt', secondary=['shoulder_elev'], comp=['trunk_flex']),
    'k_trunk_rot':    C(primary='trunk_rot', secondary=['shoulder_elev'], comp=['trunk_flex']),
    'k_pelvis_rot':   C(primary='pelvis_yaw', secondary=['trunk_tilt'], comp=['trunk_flex']),
    'k_squat':        C(primary='knee_flex', secondary=['hip_flex'], comp=['trunk_tilt'], side='b'),
    # REHAB24-6 (mocap / RGB)
    'r_arm_abduction': C(primary='shoulder_elev', secondary=['elbow_flex'], comp=['trunk_tilt']),
    'r_arm_vw':        C(primary='elbow_flex', secondary=['shoulder_elev'], comp=['trunk_flex'], side='b'),
    'r_pushup':        C(primary='elbow_flex', secondary=['hip_flex'], comp=['knee_flex'], side='b'),
    'r_leg_abduction': C(primary='hip_flex', secondary=['knee_flex'], comp=['trunk_tilt']),
    'r_lunge':         C(primary='knee_flex', secondary=['hip_flex'], comp=['trunk_flex']),
    'r_squat':         C(primary='knee_flex', secondary=['hip_flex'], comp=['trunk_tilt'], side='b'),
}
for k, v in EXERCISES.items():
    v.setdefault('pol', 1)
    v['name'] = k

# Augmented Vision clips (MediaPipe 2D; external pilot, same definitions as the v1.0 pilot)
EXERCISES.update({
    'av_squat':              C(primary='knee_flex', secondary=['hip_flex'], comp=['trunk_lean'], pol=1, name='av_squat'),
    'av_shoulder_abduction': C(primary='shoulder_elev', secondary=['elbow_flex'], comp=['trunk_lean'], pol=1, name='av_shoulder_abduction'),
    'av_slr':                C(primary='hip_flex', secondary=['knee_flex'], comp=['contra_hip_flex'], pol=1, name='av_slr'),
    'av_swiss_ball':         C(primary='knee_flex', secondary=['hip_flex'], comp=['trunk_lean'], pol=1, name='av_swiss_ball'),
})
