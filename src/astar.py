from src.grid_utils import manhattan


def astar(grid, start, goal):
    rows = grid.shape[0]
    cols = grid.shape[1]

    to_check = []
    to_check.append((manhattan(start, goal), 0, start))
    came_from = {}
    came_from[start] = None
    best_steps = {}
    best_steps[start] = 0

    while len(to_check) > 0:
        best = to_check[0]
        for item in to_check:
            if item < best:
                best = item
        to_check.remove(best)

        steps = best[1]
        square = best[2]
        if square == goal:
            return build_route(came_from, goal)
        if steps > best_steps[square]:
            continue   # a shorter route to this square was already found

        r = square[0]
        c = square[1]
        moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
        for move in moves:
            nr = r + move[0]
            nc = c + move[1]
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                continue
            if grid[nr, nc] == 1:
                continue
            new_square = (nr, nc)
            new_steps = steps + 1
            if new_square not in best_steps or new_steps < best_steps[new_square]:
                best_steps[new_square] = new_steps
                came_from[new_square] = square
                new_score = new_steps + manhattan(new_square, goal)
                to_check.append((new_score, new_steps, new_square))

    return None


def build_route(came_from, goal):
    route = []
    square = goal
    while square is not None:
        route.append(square)
        square = came_from[square]
    route.reverse()
    return route
