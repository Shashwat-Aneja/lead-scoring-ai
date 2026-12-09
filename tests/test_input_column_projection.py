from io import StringIO
import pytest
import score_leads as m

def test_projection_composes_with_raw_schema_transforms_and_aliases():
    raw=' LEFT ,RIGHT,EXTRA\n1,2,ignored\n'
    columns=['right','left']
    frame=m._read_csv_input(StringIO(raw),input_columns=columns,strip_headers=True,casefold_headers=True,expected_columns=[' LEFT ','RIGHT','EXTRA'],column_map={'left':'x','right':'y'})
    assert frame.columns.tolist()==['x','y'] and frame.iloc[0].tolist()==[1,2]
    assert columns==['right','left']

def test_projection_does_not_hide_malformed_unselected_fields(monkeypatch):
    monkeypatch.setattr(m.pd,'read_csv',lambda *a,**kw:pytest.fail('must validate entire source first'))
    with pytest.raises(ValueError,match='same number'):m._read_csv_input(StringIO('a,b,c\n1,2,3,4\n'),input_columns=['a'])

@pytest.mark.parametrize('columns',[[],['a','a'],[''],[None],'a',['a\x00']])
def test_bad_projection_precedes_open(columns):
    with pytest.raises(ValueError,match='input_columns'):m._read_csv_input('missing.csv',input_columns=columns)

def test_absent_projection_rejects_before_pandas(monkeypatch):
    monkeypatch.setattr(m.pd,'read_csv',lambda *a,**kw:pytest.fail('missing source column'))
    with pytest.raises(ValueError,match='not found'):m._read_csv_input(StringIO('a,b\n1,2\n'),input_columns=['missing'])

def test_cli_forwards_projection_to_real_reader(tmp_path,monkeypatch):
    path=tmp_path/'input.csv';path.write_text('a,b,c\n1,2,3\n')
    original=m.pd.read_csv;seen=[]
    def read(*a,**kw):
        frame=original(*a,**kw);seen.append(frame.columns.tolist());return frame
    monkeypatch.setattr(m.pd,'read_csv',read)
    try:m.main([str(path),'--input-column','a','--input-column','b'])
    except SystemExit:pass
    assert seen==[['a','b']]

@pytest.mark.parametrize('options',[{'header':0},{'header':None},{'header':0,'names':['b','a']},{'names':['b','a']}])
def test_projection_rejects_header_replacement_before_open(options,monkeypatch):
    monkeypatch.setattr(m.pd,'read_csv',lambda *a,**kw:pytest.fail('must reject overrides first'))
    with pytest.raises(ValueError,match='header and names'):
        m._read_csv_input('missing.csv',input_columns=['a'],**options)

def test_training_projection_does_not_require_candidate_label(tmp_path):
    train=tmp_path/'train.csv'; candidate=tmp_path/'candidate.csv'
    train.write_text('interaction_score,visits,total_spent,converted,unused\n1,1,10,0,x\n2,2,20,0,x\n8,8,80,1,x\n9,9,90,1,x\n')
    candidate.write_text('candidate_id,interaction_score,visits,total_spent,unused\nnew,5,5,50,x\n')
    training=['interaction_score','visits','total_spent','converted']
    for selection in (None,['candidate_id','interaction_score','visits','total_spent']):
        result=m.score_leads(train,scoring_file=candidate,input_columns=training,scoring_columns=selection,id_column='candidate_id')
        assert result['candidate_id'].tolist()==['new']
        assert result['conversion_probability'].between(0,100).all()

def test_scoring_projection_requires_candidates(capsys):
    assert m.score_leads('missing.csv',scoring_columns=['a']) is None
    assert 'scoring_columns requires scoring_file' in capsys.readouterr().out
    with pytest.raises(SystemExit):m.main(['missing.csv','--scoring-column','a'])

def test_cli_forwards_independent_candidate_projection(tmp_path,monkeypatch):
    train=tmp_path/'train.csv';candidate=tmp_path/'candidate.csv'
    train.write_text('interaction_score,visits,total_spent,converted,unused\n1,1,10,0,x\n2,2,20,0,x\n8,8,80,1,x\n9,9,90,1,x\n')
    candidate.write_text('candidate_id,interaction_score,visits,total_spent,unused\nnew,5,5,50,x\n')
    original=m.pd.read_csv;seen=[]
    def read(*a,**kw):
        frame=original(*a,**kw);seen.append(frame.columns.tolist());return frame
    monkeypatch.setattr(m.pd,'read_csv',read)
    args=[str(train),'--score-csv',str(candidate),'--id-column','candidate_id']
    for name in ['interaction_score','visits','total_spent','converted']:args+=['--input-column',name]
    for name in ['candidate_id','interaction_score','visits','total_spent']:args+=['--scoring-column',name]
    assert m.main(args)==0
    assert seen==[['interaction_score','visits','total_spent','converted'],['candidate_id','interaction_score','visits','total_spent']]
