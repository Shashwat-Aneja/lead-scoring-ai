import json
from score_leads import score_leads, export_lead_summary

def test_lead_configuration_is_auditable_after_selection(tmp_path):
    source=tmp_path/'a.csv';output=tmp_path/'s.json'
    source.write_text('interaction_score,visits,total_spent,converted\n1,1,10,0\n2,2,20,0\n8,8,80,1\n9,9,90,1\n')
    result=score_leads(source,medium_threshold=20,high_threshold=80,regularization_c=.2,balance_classes=True,top_n=1)
    export_lead_summary(result,output)
    assert json.loads(output.read_text())['model_configuration']=={'regularization_c':.2,'balance_classes':True,'medium_threshold':20.0,'high_threshold':80.0}
