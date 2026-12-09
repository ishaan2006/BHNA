import json
from bhna.admission import AdmissionQueue

def test_queue_claim_finish_and_log(tmp_path):
    q=AdmissionQueue(tmp_path,max_jobs=1,threads_per_job=2)
    jid=q.acquire(owner='test',job_id='j1')
    status=json.loads((tmp_path/'jobs/j1/status.json').read_text())
    assert status['status']=='running' and status['threads']==2
    assert q.log_path(jid).name=='job.log'
    q.finish(jid)
    assert json.loads((tmp_path/'jobs/j1/status.json').read_text())['status']=='succeeded'

def test_reaps_dead_process(tmp_path):
    q=AdmissionQueue(tmp_path)
    q.jobs.joinpath('dead').mkdir()
    (q.jobs/'dead/status.json').write_text(json.dumps({'status':'running','pid':99999999,'host':__import__('socket').gethostname()}))
    q.acquire(job_id='fresh')
    assert json.loads((q.jobs/'dead/status.json').read_text())['status']=='interrupted'
