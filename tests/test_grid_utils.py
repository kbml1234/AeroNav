from src.grid_utils import manhattan

def test_manhattan():
    first_distance = manhattan((0, 1), (2, 3))
    second_distance = manhattan((1, 2), (2, 3))
    assert first_distance == 4
    assert second_distance == 2
