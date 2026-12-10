from src.monitor import psi
def test_psi_zero():
    assert psi([.5,.5],[.5,.5])==0
def test_psi_detects_shift():
    assert psi([.5,.5],[.95,.05])>.25
