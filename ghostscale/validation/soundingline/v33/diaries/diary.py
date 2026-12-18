FEATURES = ['status_respected','comfort','status_criticised','status_sidelined','status_ignored','status_upstaged']

FEELINGS = ['int_'+s for s in ('proud','success','superior','angry','excluded','envious','resentful',
            'ashamed','insecure','enthusiastic','relaxed','anxious','sad','lonely')]

PARTNERS = [f'interaction_partner{n}' for n in range(1,6)]
