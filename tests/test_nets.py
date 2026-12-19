import nets
import pytest
import torch

FIRST = "initial_embedding.weight"


@pytest.mark.parametrize("inputs", [4, 6])
def test_load_pretrained_widens_the_first_layer_with_zeros(make_checkpoint, inputs):
    path, state = make_checkpoint(inputs)
    policy, q1, q2, log_alpha, _ = nets.load_pretrained(path)
    for net, key, width in ((policy, "policy_model", 6), (q1, "q_net1_model", 7), (q2, "q_net2_model", 7)):
        loaded = net.state_dict()
        old = state[key][FIRST]
        assert loaded[FIRST].shape[1] == width
        assert torch.equal(loaded[FIRST][:, : old.shape[1]], old)
        assert torch.count_nonzero(loaded[FIRST][:, old.shape[1]:]) == 0
        for name, value in state[key].items():
            if name != FIRST:
                assert torch.equal(loaded[name], value), name
    assert log_alpha.tolist() == [-2.0]


def test_load_pretrained_returns_the_training_state(make_checkpoint):
    net = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-5)
    net(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    path, _ = make_checkpoint(6, log_alpha=torch.tensor([-1.5]), policy_optimizer=optimizer.state_dict(), episode=32, updates=64)
    *_, log_alpha, checkpoint = nets.load_pretrained(path)
    assert log_alpha.tolist() == [-1.5]
    assert (checkpoint["episode"], checkpoint["updates"]) == (32, 64)
    assert checkpoint["policy_optimizer"]["param_groups"][0]["lr"] == 1e-5
    assert len(checkpoint["policy_optimizer"]["state"]) == 2


def test_load_pretrained_accepts_a_policy_without_critics(make_checkpoint):
    path, state = make_checkpoint(6, critics=False, episode=500)
    policy, q1, _, _, checkpoint = nets.load_pretrained(str(path))
    assert torch.equal(policy.state_dict()[FIRST], state["policy_model"][FIRST])
    assert q1.state_dict()[FIRST].shape[1] == 7
    assert checkpoint["episode"] == 500
