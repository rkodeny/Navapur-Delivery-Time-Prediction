"""Navapur delivery time training. See README for setup and assumptions."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" if (ROOT / "data/train.csv").exists() else ROOT


def group(*arrays):
    return pd.factorize(pd.MultiIndex.from_arrays(arrays))[0]


def cluster(x, y, eps):
    points, inv = np.unique(np.round(np.c_[x, y], 2), axis=0, return_inverse=True)
    return DBSCAN(eps=eps, min_samples=1).fit_predict(points)[inv.ravel()]


def rmse(e):
    return np.sqrt(np.mean(e**2))


def prepare():
    global d, n, Y, src, x, y, u, v, dist, shop, store, home, alias, veh, day, hour, minute, weekend, meal, items, cod, q, lag, approach, rate0, base, profile, food, prev, clock, raw
    train = pd.read_csv(DATA / "train.csv")
    n = len(train)
    Y = train.delivery_minutes.to_numpy(float)
    d = pd.concat(
        [train.drop(columns="delivery_minutes"), pd.read_csv(DATA / "test.csv")], ignore_index=True
    )
    src = d.order_time.str.len().to_numpy()
    t = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
    for size, fmt in [(16, "%d-%m-%Y %H:%M"), (19, "%Y-%m-%d %H:%M:%S"), (20, "%Y-%m-%dT%H:%M:%SZ")]:
        m = src == size
        t.loc[m] = pd.to_datetime(d.order_time[m], format=fmt) + pd.Timedelta(
            minutes=330 if size == 20 else 0
        )
    assert t.notna().all()
    day = (t.dt.normalize() - t.min().normalize()).dt.days.to_numpy(int)
    hour = t.dt.hour.to_numpy(int)
    minute = hour * 60 + t.dt.minute.to_numpy(int)
    clock = day * 1440 + minute + t.dt.second.to_numpy() / 60
    weekend = (t.dt.weekday.to_numpy() >= 5).astype(int)
    meal = ((hour >= 12) & (hour < 15)).astype(int) + 2 * ((hour >= 19) & (hour < 22))
    x = (d.restaurant_lon.to_numpy() - 75.04) * 107
    y = (d.restaurant_lat.to_numpy() - 16.52) * 111
    u = (d.drop_lon.to_numpy() - 75.04) * 107
    v = (d.drop_lat.to_numpy() - 16.52) * 111
    dist = np.hypot(x - u, y - v)
    food = pd.factorize(d.cuisine)[0]
    shop = group(cluster(x, y, 0.026), food)
    store = group(shop, src, d.restaurant_rating)
    # Share a kitchen across platforms unless the ratings expose collocated stores.
    spread = d.groupby([shop, src]).restaurant_rating.transform("nunique").to_numpy()
    shop = group(shop, np.where(spread > 1, store, -1))
    home = cluster(u, v, 0.041)
    veh = (
        d.rider_vehicle.str.lower()
        .map(
            dict(
                bike=0,
                motorcycle=0,
                scooter=1,
                scooty=1,
                ev=2,
                electric_scooter=2,
                bicycle=3,
                cycle=3,
                **{"e-scooter": 2},
            )
        )
        .to_numpy()
    )
    profile = group(src, veh, d.rider_age.fillna(-1))
    alias = group(profile, np.where(src == 20, 0, d.rider_rating))
    items = d.items_count.to_numpy()
    cod = d.payment_method.str.lower().isin(["cash", "cash_on_delivery", "cod"]).to_numpy(int)

    def history(k, window):
        # Strictly earlier orders only, including when timestamps tie.
        a = k * 1e6 + clock
        order = a.argsort(kind="stable")
        z = a[order]
        pos = z.searchsorted(a)
        j = order[pos - 1]
        gap = np.where(k[j] == k, clock - clock[j], 9999.0)
        return pos - z.searchsorted(a - window), gap, np.where(gap < 9999, j, np.arange(len(k)))

    q, sg, _ = history(store, 15)
    busy, lag, prev = history(alias, 20)
    approach = np.where(lag < 5000, np.hypot(x - u[prev], y - v[prev]), 0.0)
    rate0 = np.array([3.65, 4.8, 5.4, 7.5])[veh]
    base = 15 + items + 1.5 * cod + 2.6 * q + 9 * (src == 20) + 1.5 * (meal > 0)
    raw = dict(
        src=src,
        x=x,
        y=y,
        u=u,
        v=v,
        dist=dist,
        veh=veh,
        age=d.rider_age.fillna(-1).to_numpy(),
        rating=d.rider_rating.to_numpy(),
        stars=d.restaurant_rating.to_numpy(),
        food=food,
        items=items,
        cod=cod,
        price=d.order_value.to_numpy() / items,
        day=day,
        minute=minute,
        hour=hour,
        weekend=weekend,
        meal=meal,
        q=q,
        sg=sg,
        busy=busy,
        lag=lag,
        approach=approach,
        previous_distance=np.where(lag < 5000, dist[prev], 0),
        week=day // 7 % 9,
    )
    raw["last_kitchen"] = history(shop, 15)[1]
    raw["second_app"] = np.hypot(x - u[prev[prev]], y - v[prev[prev]])
    raw["same_date"] = day == day[prev]
    raw["elapsed"] = lag + lag[prev]
    raw["prior_src"] = history(group(src, shop), 30)[0]
    raw["night"] = (hour < 5) | (hour >= 23)
    raw["rider_prior"] = history(alias, 90)[0]
    raw["same_profile"] = history(profile, 30)[0]
    raw["cash"] = cod
    raw["weekday"] = t.dt.weekday.to_numpy()
    raw["time_in_slot"] = minute % 30
    for w in [5, 10, 15, 20, 30, 45, 60]:
        raw["kitchen" + str(w)] = history(shop, w)[0]
        raw["queue" + str(w)] = history(store, w)[0]
        raw["demand" + str(w)] = history(np.zeros(len(d)), w)[0]


def setup():
    global add, mul, bridges, grid, bridge_x
    bridges = np.array([-8.50, 0.65, 9.15])
    bridge_x = np.array([0.45, 1.5, 0.2])
    grid = np.arange(-15, 16)
    add = [
        (store, 0.42),
        (group(food, items), 6),
        (group(store, meal), 12),
        (group(food, meal), 5),
        (group(food, q), 6),
        (group(store, q.clip(max=4)), 18),
        (home, 4),
        (minute // 15, 10),
        (alias, 12),
        (day, 20),
    ]
    add += [(group(shop, meal), 9), (group(shop, items), 16), (group(food, meal, items.clip(max=4)), 20)]
    mul = [
        (profile, 0.75),
        (alias, 1.8),
        (day, 0.25),
        (minute // 30, 0.65),
        (group(weekend, minute // 30), 4),
        (group(day, veh), 7),
        (group(alias, hour // 2), 9),
        (group(alias, day // 7 % 9), 14),
        (group(profile, hour), 18),
    ]


def geometry(curve):
    a = x - np.interp(y, grid, curve)
    b = u - np.interp(v, grid, curve)
    bx = bridge_x
    paths = np.array([np.hypot(x - i, y - j) + np.hypot(u - i, v - j) for i, j in zip(bx, bridges)])
    return a, b, paths.min(0) - dist, paths.argmin(0)


def pool(k, I, w):
    return np.bincount(k[I], weights=w, minlength=k.max() + 1)


def fit(I, curve, steps=13, learn=True, debug=False, adjust=False):
    a, b, extra, bridge = geometry(curve)
    delays = add
    speeds = mul
    if adjust:
        delays = [
            (shop, 0.22),
            (group(food, items), 4),
            (group(shop, meal), 10),
            (group(food, meal), 6),
            (group(food, raw["kitchen15"]), 7),
            (store, 22),
            (home, 12),
            (minute // 15, 30),
            (alias, 22),
            (day, 60),
            (group(shop, items), 18),
            (group(shop, raw["kitchen15"]), 12),
        ]
        speeds = [
            (profile, 0.65),
            (alias, 0.5),
            (day, 0.55),
            (minute // 30, 1.5),
            (group(weekend, minute // 30), 35),
            (group(day, veh), 60),
            (group(alias, hour // 2), 35),
            (group(alias, day // 7 % 9), 70),
            (group(profile, hour), 55),
        ]
    sa, sb = a > 0, b > 0
    if learn:
        a = pd.Series(a).groupby(store).transform("mean").to_numpy()
        b = pd.Series(b).groupby(home).transform("mean").to_numpy()
        sa, sb = a > 0, b > 0
    intercept = base.copy()
    pace = rate0.copy()
    effects = {}
    weight = np.ones(len(I))
    target = Y[I]
    # Regularized joint estimate of queue, order and approach delays.
    if adjust:
        bx = bridge_x
        via = np.min(
            [np.hypot(x - i, y - h) + np.hypot(u[prev] - i, v[prev] - h) for i, h in zip(bx, bridges)],
            axis=0,
        )
        app = np.where((sa != sb[prev]) & (lag < 5000), via, approach)
        cols = [
            items,
            cod,
            q,
            q * q,
            items * meal,
            meal == 1,
            meal == 2,
            raw["busy"],
            lag < 10,
            lag >= 240,
            raw["demand30"] / 50,
            raw["queue5"],
            raw["queue30"],
            raw["queue60"],
        ]
        for flag in [src == 16, src == 20, meal > 0, veh == 3]:
            cols.extend([flag, flag * items, flag * q, flag * np.log1p(app)])
        for lo, hi in [(0, 10), (10, 25), (25, 60), (60, 120), (120, 240), (240, 5000)]:
            active = (lag >= lo) & (lag < hi)
            cols.extend([active, active * np.log1p(app), active * app, active * approach])
        cols.extend(
            [
                raw["same_date"],
                approach * raw["same_date"],
                raw["second_app"],
                raw["kitchen15"],
                raw["kitchen10"],
                raw["kitchen30"],
                raw["kitchen45"],
                raw["kitchen5"],
                raw["kitchen20"],
                raw["kitchen15"] ** 2,
                raw["kitchen15"] * items,
                raw["kitchen15"] * (meal > 0),
                np.log1p(approach),
                approach.clip(max=5),
                approach.clip(max=10),
            ]
        )
        for g in [src == 16, src == 20, meal == 1, meal == 2]:
            cols.extend([g, g * raw["kitchen15"], g * raw["kitchen30"], g * raw["kitchen5"], g * cod])
        for h in range(3):
            cross = (sa != sb) & (bridge == h)
            cols.extend([cross, cross * extra, cross * dist])
        # Linear interpolation within traffic slots and approach interactions.
        for rush in (9, 13, 19):
            offset = minute / 60 - rush
            wave = np.exp(-0.5 * (offset / 1.1) ** 2)
            cols.extend(
                [dist * wave * offset, dist * wave, dist * wave * (minute % 30 - 15) / 15 * offset]
            )
        cols.extend(
            [
                approach * rate0,
                app * rate0,
                approach * (lag < 20),
                approach * (lag < 45),
                approach * (day == day[prev]),
                approach * raw["busy"],
                raw["second_app"] * (lag < 25),
                (minute % 30 - 15) * dist / 15 * (hour == 17),
                (minute % 30 - 15) * dist / 15 * (hour == 20),
            ]
        )
        Z = np.column_stack(cols).astype(float)
        design = Z[I]
        shift = 0.0
    if adjust:
        base_intercept = 14 + items + 1.5 * cod + 4 * (src == 20) + 0.7 * (src == 16)
        intercept = base_intercept.astype(float)
    for it in range(steps):
        length = dist + extra * (sa != sb)
        trip = length[I] * pace[I]
        residual = target - intercept[I] - trip
        robust = weight / np.maximum(1, np.abs(residual) / (7 + 0.11 * trip))
        if adjust and it >= 3:
            robust *= np.clip(1.28 / (0.8 + (trip / 43) ** 2), 0.24, 1.45)
        for j, (k, pen) in enumerate(delays):
            old = effects.get(j, 0.0)
            residual += old if j not in effects else old[k[I]]
            val = pool(k, I, robust * residual) / (pool(k, I, robust) + pen)
            if j == 0:
                val = np.clip(val, -11, 51)
            intercept += (val - old)[k]
            residual -= val[k[I]]
            effects[j] = val
        for j, (k, pen) in enumerate(speeds, 100):
            if j in effects:
                pace /= effects[j][k]
            t = length[I] * pace[I]
            val = 1 + np.clip(
                pool(k, I, robust * t * (target - intercept[I] - t))
                / (pool(k, I, robust * t * t) + pen * np.mean(t * t)),
                -0.5,
                0.85,
            )
            pace *= val[k]
            effects[j] = val
        if adjust and it in (1, 4, 7, 10, 13):
            intercept -= shift
            weighted = design.T * robust
            coef = np.linalg.solve(
                weighted @ design + np.eye(Z.shape[1]) * 45,
                weighted @ (target - intercept[I] - length[I] * pace[I]),
            )
            shift = Z @ coef
            intercept += shift
        err = target - intercept[I] - pace[I] * length[I]
        var = (pool(alias, I, err**2) + 300) / (pool(alias, I, None) + 12)
        weight = np.clip(18 / var[alias[I]], 0.12, 1.6)
        if learn and it in (2, 4, 6, 8, 10):
            gain = extra[I] * pace[I]
            vote = (
                np.clip(
                    (target - intercept[I] - pace[I] * dist[I] - 0.5 * gain)
                    * gain
                    / (3 + 0.09 * trip) ** 2,
                    -9,
                    9,
                )
                * weight
                * (gain > 3)
            )
            for k, side, other, margin in [(store, sa, sb, a), (home, sb, sa, b)]:
                score = pool(k, I, vote * (1 - 2 * other[I]))[k]
                side[:] = np.where(abs(margin) < 2.3, score + margin * 18 > 0, margin > 0)
    if debug:
        print("train", rmse(err), "sizes", len(var), flush=True)
    return intercept, pace, sa, sb, extra, bridge, effects, var


def refine(I, debug=False):
    # Infer the bank boundary from repeated locations. Dynamic programming
    # chooses a smooth path through a grid of weighted side observations.
    curve = 0.45 + 1.8 * np.sin(0.28 * grid)
    levels = np.arange(-4, 4.01, 0.05)
    for iteration in range(3):
        fixed, pace, sa, sb, extra, _, _, var = fit(I, curve, 8, True, debug)
        gap = pace[I] * extra[I]
        vote = np.clip(
            (Y[I] - fixed[I] - pace[I] * dist[I] - 0.5 * gap) * gap / (3 + 0.1 * pace[I] * dist[I]) ** 2,
            -8,
            8,
        ) * np.clip(18 / var[alias[I]], 0.15, 1.5)
        X = np.r_[x[I], u[I]]
        Z = np.r_[y[I], v[I]]
        W = np.r_[vote * (1 - 2 * sb[I]), vote * (1 - 2 * sa[I])]
        cost = np.zeros((len(grid), len(levels)))
        for j, h in enumerate(grid):
            m = (abs(Z - h) < 0.7) & (abs(X) < 4)
            adj = X[m] - np.interp(Z[m], grid, curve) + curve[j]
            cost[j] = np.cumsum(
                np.bincount(
                    levels.searchsorted(adj),
                    weights=W[m] * (1 - abs(Z[m] - h) / 0.7),
                    minlength=len(levels) + 1,
                )[:-1]
            )
        cost += 3 * (levels[None, :] - curve[:, None]) ** 2
        trans = 18 * (levels[:, None] - levels[None, :]) ** 2
        path = []
        for j in range(1, len(grid)):
            z = cost[j - 1, :, None] + trans
            path.append(z.argmin(0))
            cost[j] += z.min(0)
        k = cost[-1].argmin()
        curve[-1] = levels[k]
        for j in reversed(range(len(path))):
            k = path[j][k]
            curve[j] = levels[k]
        if debug:
            print(curve.round(2), flush=True)
    curve[grid < -11] = np.clip(curve[grid < -11], 0.6, 1.15)
    return curve


def features(I, J, curve):
    fixed, pace, sa, sb, extra, bridge, eff, var = fit(I, curve, 16)
    length = dist + extra * (sa != sb)
    travel = length * pace
    pred = fixed + travel
    residual = Y[I] - pred[I]
    anchor = rate0 * length * eff[102][day] * eff[103][minute // 30] * eff[104][mul[4][0]]
    out = {key: z[J] for key, z in raw.items()}
    for j, (k, _) in enumerate(add):
        out["delay" + str(j)] = eff[j][k[J]]
    for j, (k, _) in enumerate(mul, 100):
        out["speed" + str(j)] = eff[j][k[J]]
    for key, z in dict(
        fixed=fixed,
        pace=pace,
        travel=travel,
        pred=pred,
        length=length,
        cross=sa != sb,
        bridge=bridge,
        extra=extra,
        anchor=anchor,
        delta=anchor - travel,
        error=np.sqrt(var[alias]),
        relative=pace / rate0,
        wait=np.maximum(0, pred[prev] - lag),
        last=pred[prev],
        side=sa,
        bank=np.minimum(abs(x - np.interp(y, grid, curve)), abs(u - np.interp(v, grid, curve))),
        access=approach * pace,
        queue=q * items,
    ).items():
        out[key] = z[J]
    for name, k in [
        ("r", alias),
        ("h", home),
        ("s", store),
        ("a", group(alias, hour // 3)),
        ("z", group(alias, np.floor(x / 3), np.floor(y / 3))),
    ]:
        count = pool(k, I, None)
        out[name + "count"] = count[k[J]]
        for suffix, w in [
            ("bias", residual),
            ("risk", abs(residual)),
            ("slow", residual > 9),
            ("fast", residual < -9),
        ]:
            out[name + suffix] = (pool(k, I, w) / (count + 8))[k[J]]
    # Profile groups can represent multiple couriers. Estimate local bias
    # using training examples close in pickup location or time of day.
    local = np.zeros((len(J), 5))
    for rider in np.unique(alias[J]):
        pos = np.flatnonzero(alias[I] == rider)
        T = I[pos]
        query = np.flatnonzero(alias[J] == rider)
        if len(T) < 5:
            continue
        for start in range(0, len(query), 192):
            idx = query[start : start + 192]
            test = J[idx, None]
            radius = (x[test] - x[T]) ** 2 + (y[test] - y[T]) ** 2
            dt = abs(minute[test] - minute[T]) / 60
            dt = np.minimum(dt, 24 - dt)
            near = np.exp(-radius / 12)
            same = np.exp(-(dt**2) / 2)
            for j, w in enumerate(
                [near, same, near * same, near * ((day[test] // 7) % 9 == (day[T] // 7) % 9)]
            ):
                local[idx, j] = (w @ residual[pos]) / (w.sum(1) + 5)
            local[idx, 4] = (near @ (residual[pos] < -8)) / (near.sum(1) + 6)
    for j, z in enumerate(local.T):
        out["local" + str(j)] = z
    # Previous dispatch timing and approach via the nearest bridge.
    bx = bridge_x
    arrival = np.min(
        [
            np.hypot(x[J] - i, y[J] - h) + np.hypot(u[prev[J]] - i, v[prev[J]] - h)
            for i, h in zip(bx, bridges)
        ],
        axis=0,
    )
    out["approach_route"] = np.where((sa[J] != sb[prev[J]]) & (lag[J] < 240), arrival, approach[J])
    out["free"] = lag[J] - pred[prev[J]]
    out["relative_wait"] = out["approach_route"] * pace[J] - out["free"]
    out["prior_trip"] = travel[prev[J]]
    out["prior_fixed"] = fixed[prev[J]]
    out["prior_items"] = items[prev[J]]
    out["prior_shop"] = np.hypot(x[J] - x[prev[J]], y[J] - y[prev[J]])
    out["prior_hour"] = hour[prev[J]]
    out["expected"] = fixed[J] + anchor[J]
    out["rate_ratio"] = travel[J] / (anchor[J] + 0.01)
    out["fast_share"] = (
        pool(alias, I, Y[I] < 0.74 * (fixed[I] + anchor[I])) / (pool(alias, I, None) + 5)
    )[alias[J]]
    alt, rate, side1, side2, _, _, terms, risk = fit(I, curve, 14, adjust=True)
    alt_travel = rate * (dist + extra * (side1 != side2))
    alt_pred = alt + alt_travel
    out["alternative"] = alt_pred[J]
    out["alternative_fixed"] = alt[J]
    out["alternative_travel"] = alt_travel[J]
    out["alternative_diff"] = alt_pred[J] - pred[J]
    out["alternative_risk"] = risk[alias[J]]
    out["alternative_free"] = lag[J] - alt_pred[prev[J]]
    out["alternative_prep"] = terms[0][shop[J]]
    out["alternative_rate"] = rate[J]
    out["alternative_offset"] = alt[J] - fixed[J]
    out["alternative_cross"] = side1[J] != side2[J]
    out["pred"] = 0.15 * pred[J] + 0.85 * alt_pred[J]
    out["kitchen_items"] = out["alternative_prep"] * items[J]
    out["kitchen_volume"] = out["alternative_prep"] * raw["kitchen15"][J]
    out["pace_day"] = terms[102][day[J]]
    out["pace_slot"] = terms[103][minute[J] // 30]
    out["mode_speed"] = rate[J] / (out["pace_day"] * out["pace_slot"])
    out["rain_length"] = out["pace_day"] * length[J]
    out["rain_trip"] = out["pace_day"] * alt_travel[J]
    out["approach_dur"] = rate[J] * approach[J]
    out["cross_time"] = extra[J] * rate[J] * (side1[J] != side2[J])
    out["pickup_time"] = rate[J] * out["approach_route"]
    out["unavailable"] = np.maximum(0, alt_pred[prev[J]] - lag[J])
    out["free_time"] = np.maximum(lag[J] - alt_pred[prev[J]], 0)
    out["prep_less_approach"] = alt[J] - out["approach_dur"]
    out["speed_adj"] = rate[J] / rate0[J]
    out["day_wait"] = out["pace_day"] * approach[J]
    out["route_ratio"] = dist[J] / length[J]
    # Score previous assignments by how plausible it is that a courier is
    # free near the current kitchen. No future events or prior labels needed.
    prior = J
    candidates = []
    for k in range(8):
        prior = prev[prior]
        elapsed = clock[J] - clock[prior]
        air = np.hypot(x[J] - u[prior], y[J] - v[prior])
        road = np.min(
            [
                np.hypot(x[J] - i, y[J] - h) + np.hypot(u[prior] - i, v[prior] - h)
                for i, h in zip(bx, bridges)
            ],
            axis=0,
        )
        route = np.where(side1[J] == side2[prior], air, road)
        idle = elapsed - alt_pred[prior]
        prob = 1 / (1 + np.exp(np.clip(-idle / (3 + 0.06 * alt_pred[prior]), -25, 25)))
        nearby = np.exp(-0.35 * route)
        w = prob * nearby * np.exp(-np.maximum(idle, 0) / 75) * (elapsed > 0)
        candidates.append((w, air, route, idle, prob, elapsed))
        if k < 3:
            out[f"possible{k}"] = w
            out[f"road{k}"] = route
            out[f"idle{k}"] = idle
            out[f"radius{k}"] = air
    w, air, road, idle, prob, elapsed = np.stack(candidates).transpose(1, 0, 2)
    out["availability"] = w.sum(0)
    out["ready"] = prob.sum(0)
    out["best_match"] = w.max(0)
    out["effective_approach"] = (w * air).sum(0) / (w.sum(0) + 0.002)
    out["effective_route"] = (w * road).sum(0) / (w.sum(0) + 0.002)
    out["likely_distance"] = road[w.argmax(0), np.arange(len(J))]
    out["effective_idle"] = (w * idle).sum(0) / (w.sum(0) + 0.002)
    # Estimate normal travel time from vehicle, day and time, then
    # model riders whose reported times are frequently shorter.
    typical = rate0 * terms[102][day] * terms[103][minute // 30]
    typical *= np.array([1.11, 1.15, 1.19, 1.14])[veh]
    reference = typical * (dist + extra * (side1 != side2))
    T = alt + reference
    out["standard"] = T[J]
    out["standard_trip"] = reference[J]
    out["standard_gap"] = T[J] - alt_pred[J]
    out["fraction"] = reference[J] / np.maximum(T[J], 1)
    ratio = Y[I] / np.maximum(T[I], 5)
    count = pool(alias, I, None)
    for tag, V in [
        ("low", ratio < 0.72),
        ("high", ratio > 1.02),
        ("spread", (ratio - 1) ** 2),
        ("level", ratio - 1),
    ]:
        out[tag] = (pool(alias, I, V) / (count + 2))[alias[J]]
    # Average the two regimes under squared error loss.
    short = 0.84 * alt + 0.32 * reference
    normal = alt + reference
    gap = normal - short
    mix = np.clip(
        pool(alias, I, (normal[I] - Y[I]) * gap[I]) / (pool(alias, I, gap[I] ** 2) + 400), 0, 0.95
    )
    out["estimated_short"] = short[J]
    out["mixture"] = normal[J] - mix[alias[J]] * gap[J]
    out["mix_shift"] = out["mixture"] - alt_pred[J]
    out["mix_weight"] = mix[alias[J]]
    out["kitchen_prior"] = terms[0][shop[J]] + terms[5][store[J]]
    return pd.DataFrame(out, index=J).astype("float32")


def fit_crossings(I, curve):
    """Estimate bridge coordinates on the outer training partition only."""
    from scipy.optimize import least_squares

    fixed, pace, sa, sb, _, bridge, _, variance = fit(I, curve, 14, adjust=True)
    for j in range(3):
        rows = I[(sa[I] != sb[I]) & (bridge[I] == j) & (variance[alias[I]] < 45)]
        start = [bridge_x[j], bridges[j], 0.0, 1.0]

        def residual(params):
            east, north, bias, multiplier = params
            route = np.hypot(x[rows] - east, y[rows] - north) + np.hypot(u[rows] - east, v[rows] - north)
            return Y[rows] - fixed[rows] - bias - pace[rows] * multiplier * route

        solution = least_squares(residual, start, loss="soft_l1", f_scale=4)
        bridge_x[j], bridges[j] = solution.x[:2]


def structural(I, J, curve, expanded=False):
    """Estimate travel pace, approach delay, kitchen and time effects jointly."""
    fixed, rate, left, right, extra, bridge, terms, var = fit(I, curve, 14, adjust=True)
    cross = left != right
    length = dist + cross * extra
    trip = length * rate
    early = pool(
        alias,
        I,
        Y[I]
        < 0.72
        * (fixed[I] + rate0[I] * length[I] * terms[102][day[I]] * terms[103][minute[I] // 30] * 1.14),
    ) / (pool(alias, I, None) + 6)
    normal = early[alias] < 0.11
    # Candidate courier trajectories with probability of still being free.
    nrow = len(d)
    event = np.arange(nrow)
    prevs = []
    for _ in range(12):
        event = prev[event]
        prevs.append(event)
    D = np.stack(prevs)
    delta = clock - clock[D]
    prior_duration = (fixed + trip)[D]
    gap = delta - prior_duration
    air = np.hypot(x - u[D], y - v[D])
    approach_km = np.where(
        left != right[D],
        np.min(
            [np.hypot(x - i, y - h) + np.hypot(u[D] - i, v[D] - h) for i, h in zip(bridge_x, bridges)],
            axis=0,
        ),
        air,
    )
    possibility = 1 / (
        1 + np.exp(np.clip(-gap / (2.6 + 0.045 * prior_duration + 2 * (src == 16)), -26, 26))
    )
    chance = possibility * np.exp(-0.42 * air - np.maximum(gap, 0) / 115) * (delta > 0)
    # Suppress an older drop if it already explains an intermediate pickup.
    density = pool(alias, I, lag[I] < 20) / (pool(alias, I, None) + 1)
    prior = 0.008 + 0.14 * density[alias]
    for j in range(1, len(D)):
        i = D[j - 1]
        mass = chance[: len(D) - j, i].sum(axis=0) + prior
        chance[j:] *= 1 - 0.92 * chance[: len(D) - j, i] / mass
    total = chance.sum(0)
    w = chance / (total + 0.004)
    mean_air = (w * air).sum(0)
    mean_path = (w * approach_km).sum(0)
    mass = w.max(0)
    # Local speed estimates use only labels in the fitted partition.
    loc = np.zeros((len(J), 10))
    R = Y[I] - fixed[I] - trip[I]
    speed = trip[I] / (trip[I] + 18)
    response = np.clip(R / (trip[I] + 18), -0.48, 0.48) * speed
    for key in np.unique(alias[J]):
        ids = np.flatnonzero(alias[I] == key)
        F = I[ids]
        pos = np.flatnonzero(alias[J] == key)
        if len(ids) < 8:
            continue
        for start in range(0, len(pos), 192):
            rows = pos[start : start + 192]
            qidx = J[rows, None]
            spatial = np.exp(-((x[qidx] - x[F]) ** 2 + (y[qidx] - y[F]) ** 2) / 20)
            dh = np.abs(minute[qidx] - minute[F]) / 60
            near = np.exp(-np.minimum(dh, 24 - dh) ** 2 / 2)
            last = np.abs(minute[prev[qidx]] - minute[prev[F]]) / 60
            lnear = np.exp(-np.minimum(last, 24 - last) ** 2 / 3)
            same_week = day[qidx] // 7 % 9 == day[F] // 7 % 9
            for m, kernel in enumerate(
                [spatial * near, spatial * same_week, lnear, spatial * lnear, spatial]
            ):
                loc[rows, m] = (
                    (kernel @ response[ids]) / (kernel @ (speed[ids] ** 2) + 1.8) * trip[J[rows]]
                )
                loc[rows, m + 5] = (kernel @ R[ids]) / (kernel.sum(1) + 8)
    result = {
        f"region{k}": col[J]
        for k, col in enumerate(
            [
                mean_air,
                mean_path,
                total,
                mass,
                density[alias],
                mean_air * rate,
                mean_path * rate,
                mean_air * rate0,
                (w * gap).sum(0),
                (chance > 0.02).sum(0),
                chance[0],
                chance[1],
                (w * trip[D]).sum(0),
                approach_km[0],
                np.sqrt((w * (air - mean_air) ** 2).sum(0)),
            ]
        )
    }
    result.update({f"kernel{i}": col for i, col in enumerate(loc.T)})
    # Partial pooling of kitchen and shift delays, using separate penalties
    # for rare stores, meal windows and delivery destinations.
    t = minute / 60
    traffic = terms[103][minute // 30]
    rain = terms[102][day]
    pace = rate / traffic / rain
    cols = [
        np.ones(nrow),
        items,
        cod,
        items > 1,
        items > 3,
        src == 20,
        src == 16,
        meal == 1,
        meal == 2,
        weekend,
        raw["busy"],
        lag < 10,
        raw["same_date"],
        np.log1p(approach),
        np.minimum(approach, 6),
        np.log1p(mean_air),
        mean_air,
        mean_path,
        mass,
        mean_air * mass,
        mean_air * density[alias],
        mean_air * pace,
        mean_air * rain,
        mean_air * traffic,
        mean_air * (src == 20),
        air[1],
        air[1] * (lag < 25),
        (gap[0] < 0) * air[0],
        (gap[0] < 0) * mean_air,
        approach * pace,
        approach * rain,
        approach * traffic,
    ]
    for k in [5, 10, 15, 20, 30, 45, 60]:
        cols.extend([raw["kitchen" + str(k)], raw["queue" + str(k)]])
    for bin_ in [
        src == 16,
        src == 20,
        meal == 1,
        meal == 2,
        veh == 3,
        lag < 25,
        lag < 60,
        lag > 180,
        ~normal,
    ]:
        cols.extend(
            [bin_, bin_ * items, bin_ * cod, bin_ * raw["kitchen15"], bin_ * approach, bin_ * mean_air]
        )
    for h in range(3):
        mask = cross & (bridge == h)
        cols.extend([mask, mask * extra, mask * length, mask * left])
    for mid, sigma in [(9, 1.05), (13, 1), (19, 1.3)]:
        r = (t - mid) / sigma
        cols.extend(
            [np.exp(-0.5 * r * r) * r * (minute % 30 - 15) / 15 * trip, np.exp(-0.5 * r * r) * trip]
        )
    Z = np.column_stack(cols).astype(float)
    ZF = Z[I]
    # Profile-specific time-of-day and previous shift adjustments.
    delays = [
        (shop, 0.16),
        (group(food, items), 9),
        (store, 18),
        (group(shop, meal), 12),
        (group(food, meal), 5),
        (group(shop, items), 20),
        (home, 16),
        (alias, 12),
        (group(shop, raw["kitchen15"]), 14),
        (group(alias, hour[prev] // 3), 28),
        (group(alias, hour // 3), 24),
        (minute // 30, 16),
        (day, 24),
    ]
    factors = [
        (alias, 0.35),
        (day, 0.45),
        (minute // 30, 0.6),
        (group(weekend, minute // 30), 70),
        (group(day, veh), 40),
        (group(alias, hour // 2), 14),
        (group(alias, hour[prev] // 3), 19),
        (group(alias, day // 7 % 9), 35),
        (group(alias, left), 20),
    ]
    start = 14 + items + 1.5 * cod + 4 * (src == 20) + 0.7 * (src == 16)
    fixed = start + terms[0][shop]
    effect = {0: terms[0]}
    rate = pace * rain * traffic
    shift = 0.0
    for step in range(10):
        travel = length[I] * rate[I]
        res = Y[I] - fixed[I] - travel
        weight = np.clip(18 / (var[alias[I]] + 2), 0.10, 1.6) * np.clip(
            1.3 / (1 + (travel / 40) ** 2), 0.25, 1.3
        )
        weight /= np.maximum(1, abs(res) / (6 + 0.13 * travel))
        for j, (key, lam) in enumerate(delays):
            if j in effect:
                fixed -= effect[j][key]
                res += effect[j][key[I]]
            term = pool(key, I, res * weight) / (pool(key, I, weight) + lam)
            effect[j] = term
            fixed += term[key]
            res -= term[key[I]]
        if step in (0, 2, 5, 9):
            fixed -= shift
            mat = ZF.T * weight
            beta = np.linalg.solve(mat @ ZF + np.eye(Z.shape[1]) * 55, mat @ (Y[I] - fixed[I] - travel))
            shift = Z @ beta
            fixed += shift
        for j, (key, lam) in enumerate(factors, 100):
            if j in effect:
                rate /= effect[j][key]
            tr = length[I] * rate[I]
            val = pool(key, I, weight * tr * (Y[I] - fixed[I] - tr)) / (
                pool(key, I, weight * tr**2) + lam * 450
            )
            effect[j] = 1 + np.clip(val, -0.5, 0.85)
            rate *= effect[j][key]
    newtrip = length * rate
    prediction = fixed + newtrip
    result.update(
        {
            f"joint{k}": col[J]
            for k, col in enumerate(
                [
                    fixed,
                    newtrip,
                    rate,
                    shift,
                    prediction,
                    prediction - (start + terms[0][shop] + trip),
                    newtrip - trip,
                    rate * mean_air,
                    rate * mean_path,
                    effect[0][shop],
                    effect[9][delays[9][0]],
                    effect[106][factors[6][0]],
                ]
            )
        }
    )
    if expanded:
        return contextual(
            I,
            J,
            curve,
            result,
            fixed,
            rate,
            newtrip,
            prediction,
            left,
            right,
            D,
            delta,
            air,
            approach_km,
            terms,
            effect,
        )
    return pd.DataFrame(result, index=J).astype("float32")


def baseline(A, B, y, seed):
    """Return two general checkpoints and one specialist on route features."""

    def clean(X):
        return ((X.low < 0.105) | (X.error < 5)) & (X.error < 7.25)

    def scale(X):
        return (15 + 0.85 * X.alternative_travel + 0.59 * X.alternative_fixed).clip(
            18, 150
        ).to_numpy() / 40

    results = []
    for safe in [False, True]:
        idx = clean(A).to_numpy() if safe else np.ones(len(A), bool)
        m = CatBoostRegressor(
            iterations=880,
            learning_rate=0.069,
            depth=6,
            random_seed=seed,
            l2_leaf_reg=6,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
            border_count=100,
            rsm=0.48,
        )
        m.fit(A.loc[idx], ((y - A.pred.to_numpy()) / scale(A))[idx])
        for ntree in ([880] if safe else [320, 880]):
            point = B.pred.to_numpy() + scale(B) * m.predict(B, ntree_end=ntree, thread_count=1)
            results.append(point)
    return np.array(results).T


def regular(X):
    """Identify more consistent profiles using only statistics from the fitted partition."""
    return (((X.low < 0.105) | (X.error < 5)) & (X.error < 7.25)).to_numpy()


def enrich(X, Z):
    P = X.join(Z)
    P["anchor3"] = P.joint4 * 0.78 + P.alternative * 0.22
    P["diff3"] = P.anchor3 - P.pred
    P["diff4"] = P.joint0 - P.alternative_fixed
    P["home_risk"] = P.cross_time / (1 + P.hcount)
    P["free_distance"] = P.idle0.clip(lower=0) / (P.approach + 0.3)
    P["gap_drive"] = P.idle0 - P.region7
    P["gap_wait"] = P.idle0 - P.region6
    P["rest_wait"] = P.joint0 - P.region6
    P["speed_factor"] = P.joint2 / (P.pace_day * P.pace_slot)
    P["long"] = P.joint1 / (P.joint0.clip(lower=4) + 10)
    P["rush_hr"] = P.pace_slot * P.pace_day
    P["prior_diff"] = (P.hour - P.prior_hour) % 24
    P["high_risk"] = P.low > 0.26
    P["rain_flag"] = P.pace_day > 1.17
    P["supply"] = P.region4 * P.standard_trip
    P["weighted_distance"] = P.dist * P.joint2
    P["prior_ratio"] = P.lag / (P["last"].clip(lower=3))
    P["standard_ratio"] = P.joint1 / (1 + P.standard_trip)
    P["kitchen_ratio"] = P.joint0 / (1 + P.standard_trip)
    P["dept"] = P.region6 * P.region3
    return P.astype("float32")


def boosted(A, B, y, seed):
    """Fit separate duration-scaled regressors for regular profiles and all orders."""

    def scale(X):
        return (14 + 0.7 * X.joint1 + 0.65 * X.joint0).clip(20, 130).to_numpy() / 36

    target = (y - A.anchor3.to_numpy()) / scale(A)
    results = []
    for safe in [True, False]:
        idx = regular(A) if safe else np.ones(len(A), bool)
        m = CatBoostRegressor(
            iterations=1750 if safe else 980,
            learning_rate=0.074,
            depth=6,
            random_seed=seed + 113,
            l2_leaf_reg=5,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
            border_count=96,
            rsm=0.34,
        )
        m.fit(A.loc[idx], target[idx])

        results.append(B.anchor3.to_numpy() + scale(B) * m.predict(B, thread_count=1))
    return np.column_stack(results)


def neural(A, B, y, seed):
    """Average four networks per population with alternating tanh and ReLU activations."""
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    cols = """joint0 joint1 joint2 joint3 joint5 joint6 joint7 joint8 joint9 joint10 joint11
        region0 region1 region2 region3 region4 region6 region7 region9 region10 region11 region13 region14
        kernel0 kernel1 kernel2 kernel3 kernel4 kernel5 kernel6 kernel7 kernel8 kernel9
        diff3 diff4 alternative_diff alternative_travel alternative_prep alternative_rate alternative_fixed
        alternative_risk pace_day pace_slot speed_factor speed_adj veh age rating src
        approach radius1 prior_shop lag free prior_ratio prior_hour prior_diff same_date
        effective_route effective_approach ready busy q kitchen5 kitchen15 kitchen30 last_kitchen
        items meal cod delay1 delay2 delay3 delay6 delay8 speed100 speed101 speed105 speed106
        speed107 speed108 rain_trip local0 local1 local2 local3 rcount scount hcount error
        extra cross route_ratio bridge bank x y u v time_in_slot minute kitchen_volume kitchen_items
        standard_trip mix_shift low high spread level estimated_short""".split()

    def features(X):
        V = X[cols].copy()
        V["weekday"] = X.weekday
        for k in [
            "lag",
            "last_kitchen",
            "rcount",
            "hcount",
            "scount",
            "approach",
            "radius1",
            "prior_ratio",
        ]:
            V[k] = np.log1p(V[k])
        V["free"] = np.arcsinh(X.free / 12)
        V["early"] = X.low > 0.23
        V["prox"] = X.lag < 20
        V["missing"] = X.age < 0
        V["C"] = X.src == 20
        V["app"] = X.approach * (X.lag > 15)
        V["rush"] = np.exp(-(((X.minute - 1140) / 85) ** 2))
        V["peak"] = np.exp(-(((X.minute - 540) / 75) ** 2))
        V["lunch"] = np.exp(-(((X.minute - 780) / 68) ** 2))
        V["near_river"] = np.log1p(X.bank)
        V["phase"] = X["week"]
        return V.to_numpy(np.float32)

    def scale(X):
        return (20 + 0.7 * X.joint1 + 0.48 * X.joint0).clip(20, 135).to_numpy() / 40

    target = (y - A.anchor3.to_numpy()) / (scale(A) * 5)
    estimates = []
    for safe in [True, False]:
        I = regular(A) if safe else np.ones(len(A), bool)
        Z = StandardScaler()
        X = Z.fit_transform(features(A.loc[I])).clip(-4.5, 4.5)
        T = Z.transform(features(B)).clip(-4.5, 4.5)
        preds = []
        for k in range(4):
            model = MLPRegressor(
                hidden_layer_sizes=(48, 24),
                activation="relu" if k % 2 else "tanh",
                alpha=0.65,
                batch_size=512,
                learning_rate_init=0.003,
                random_state=seed + 117 * k,
                max_iter=85,
                early_stopping=True,
                n_iter_no_change=8,
                validation_fraction=0.11,
                tol=0.0003,
            )
            model.fit(X, target[I])
            preds.append(model.predict(T))
        estimates.append(B.anchor3.to_numpy() + 5 * scale(B) * np.mean(preds, axis=0))
    return np.column_stack(estimates)


def mixture_prediction(A, B, y):
    """Model two duration regimes within a coarse rider profile using soft assignments."""
    from sklearn.linear_model import Ridge

    def basis(X):
        p = X.alternative_fixed
        t = X.standard_trip
        return np.column_stack(
            [
                np.ones(len(X)) * 15,
                p,
                t,
                X.joint0 - p,
                X.alternative_travel,
                X.joint1 - X.alternative_travel,
                X.rain_trip - X.alternative_travel,
                X.approach.clip(upper=8),
                X.region0,
                X.joint7 / 6,
                X["items"] * 1.5,
                X.kernel0,
                X.kernel1,
                X.kernel2,
                X.kernel3,
                X.kernel4,
                X.local0,
                X.local1,
                X.local2,
                X.local3,
                (X.lag < 20) * 4,
                (X.lag < 40) * 3,
                (X.lag > 240) * 3,
                X.delay0 / 3,
                (X.region4 * X.standard_trip),
                X.dist,
                (X.minute % 30 - 15) / 10,
                X.extra * X.alternative_cross,
                X.region3 * 4,
            ]
        )

    def keys(X):
        return np.column_stack([X.src, X.veh, X.age, X.rating])

    tr, te = basis(A), basis(B)
    use = (A.low > 0.28).to_numpy()
    base = A.alternative_fixed.to_numpy() * 0.94 + 0.545 * A.standard_trip.to_numpy()
    base_q = B.alternative_fixed.to_numpy() * 0.94 + 0.545 * B.standard_trip.to_numpy()
    prior = Ridge(alpha=1200, fit_intercept=False).fit(tr[use], (y - base)[use])
    base += prior.predict(tr)
    base_q += prior.predict(te)
    trainkeys = keys(A)
    testkeys = keys(B)
    result = base_q.copy()
    for key in np.unique(testkeys[(B.low > 0.08).to_numpy()], axis=0):
        I = np.flatnonzero((trainkeys == key).all(axis=1))
        J = np.flatnonzero((testkeys == key).all(axis=1))
        if len(I) < 40 or len(J) == 0:
            continue
        s = tr[I]
        t = te[J]
        yr = y[I] - base[I]
        coeff = Ridge(alpha=1800, fit_intercept=False).fit(s, yr)
        result[J] += coeff.predict(t)
        # Regime-specific means, shrunk toward the shared regression.
        e = y[I] - base[I] - coeff.predict(s)
        p = A.standard_trip.to_numpy()[I] + 12
        delta = B.standard_trip.to_numpy()[J] + 12
        w = 1 / (1 + np.exp(np.clip(-e / p * 24, -25, 25)))
        for it in range(12):
            params = []
            for weight in [1 - w, w]:
                est = Ridge(alpha=950, fit_intercept=False).fit(s, e, sample_weight=weight)
                mu = est.predict(s)
                var = (np.sum(weight * ((e - mu) / p) ** 2) + 0.5) / (weight.sum() + 30)
                var = np.clip(var, 0.008, 0.06)
                params.append((est, np.log(var) * (-0.5) - 0.5 * ((e - mu) / p) ** 2 / var))
            prior_prob = (w.sum() + 6) / (len(w) + 12)
            w = 1 / (
                1
                + np.exp(
                    np.clip(params[0][1] - params[1][1] + np.log((1 - prior_prob) / prior_prob), -25, 25)
                )
            )
        hi = params[1][0].predict(t)
        lo = params[0][0].predict(t)
        result[J] += lo + (hi - lo) * prior_prob
    return result


def variable(A, B, y, seed):
    """Shallow trees for mixed profiles and the subset with frequent short reports."""

    def matrix(X):
        v = X[
            [
                "low",
                "high",
                "spread",
                "level",
                "estimated_short",
                "standard_trip",
                "alternative_travel",
                "alternative_fixed",
                "mix_weight",
                "joint0",
                "joint1",
                "joint2",
                "cross",
                "dist",
                "extra",
                "region0",
                "region1",
                "region2",
                "region3",
                "region4",
                "region6",
                "region7",
                "kernel0",
                "kernel1",
                "kernel2",
                "kernel3",
                "kernel4",
                "kernel5",
                "kernel6",
                "kernel7",
                "kernel8",
                "kernel9",
                "lag",
                "effective_approach",
                "alternative_free",
                "free",
                "free_time",
                "approach",
                "minute",
                "weekday",
                "src",
                "age",
                "veh",
                "rating",
                "day",
                "week",
                "local0",
                "local1",
                "local2",
                "local3",
                "prior_hour",
                "x",
                "y",
                "u",
                "v",
                "items",
                "error",
                "pace_slot",
                "pace_day",
                "alternative_prep",
                "kitchen15",
                "cod",
                "price",
                "busy",
                "approach_dur",
                "prior_trip",
                "prior_fixed",
                "prior_shop",
                "hcount",
                "hbias",
                "hrisk",
                "hfast",
                "hslow",
                "effective_route",
                "radius1",
                "radius2",
                "ready",
                "approach_route",
            ]
        ].copy()
        v["early_arrival"] = X.lag - X.prior_fixed - 0.3 * X.prior_trip
        v["late_arrival"] = X.lag - X.prior_fixed - 1.45 * X.prior_trip
        v["pickup_cost"] = X.approach_dur - X.alternative_fixed
        return v

    def scale(X):
        return (12 + X.standard_trip).clip(12, 105).to_numpy() / 30

    def base(X):
        return (0.46 * X.mixture + 0.23 * X.joint4 + 0.31 * X.alternative).to_numpy()

    response = (y - base(A)) / scale(A)
    out = []
    for use in [~regular(A), (A.low > 0.29).to_numpy()]:
        m = CatBoostRegressor(
            iterations=520,
            learning_rate=0.058,
            depth=4,
            random_seed=seed + 4,
            l2_leaf_reg=7,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
            border_count=64,
            rsm=0.7,
        )
        m.fit(matrix(A.loc[use]), response[use])
        out.append(base(B) + scale(B) * m.predict(matrix(B), ntree_end=520, thread_count=1))
    return np.column_stack(out)


def deep(A, B, y, seed):
    """Fit a deeper residual model on the more consistent group."""

    def scale(X):
        return (12 + 0.84 * X.joint1 + 0.46 * X.joint0).clip(19, 140).to_numpy() / 36

    target = (y - A.anchor3.to_numpy()) / scale(A)
    idx = regular(A)
    m = CatBoostRegressor(
        iterations=2650,
        learning_rate=0.065,
        depth=7,
        random_seed=seed + 709,
        l2_leaf_reg=5,
        verbose=False,
        allow_writing_files=False,
        thread_count=1,
        border_count=96,
        rsm=0.26,
    )
    m.fit(A.loc[idx], target[idx])
    return B.anchor3.to_numpy() + scale(B) * m.predict(B, ntree_end=2650, thread_count=1)


def timing_features(X):
    """Interactions between approach time, preparation and courier availability."""
    Z = {}
    kitchen = (
        14 + X["items"] + X.cod * 1.5 + X.joint9 + X.kitchen15 * 2.6 + X.delay1 + X.delay2 + X.delay3
    )
    Z["work"] = kitchen
    Z["rush_adjusted"] = X.pace_slot * X.standard_trip / X.pace_day
    Z["local_pace"] = X.joint1 / (X.standard_trip + 1)
    Z["calm_pace"] = X.joint2 / (X.pace_day * X.pace_slot)
    Z["last_ready"] = X.prior_trip + X.prior_fixed
    Z["idle_pct"] = X.idle0 / (Z["last_ready"] + 5)
    Z["idle_margin"] = X.idle0 / (2.7 + Z["last_ready"] * 0.051)
    Z["busy_margin"] = X.free / (2.7 + Z["last_ready"] * 0.051)
    Z["handoff"] = X.approach_dur - X.idle0
    Z["propagation"] = X.approach_dur - X.idle0 - kitchen
    Z["uncertainty"] = X.region14 * X.joint2
    Z["prior_demand"] = X.demand15 - 0.25 * X.demand60
    Z["kitchen_margin"] = X.joint0 - kitchen
    Z["driver_margin"] = X.region6 - kitchen
    Z["implicit"] = X.joint0 - X.joint3 - kitchen
    Z["overlap"] = X.joint3 - X.region6
    Z["prior_speed"] = X.prior_trip / (X.previous_distance + 0.5)
    Z["expected_free"] = X.lag - X.prior_trip
    for j in range(3):
        Z[f"travel{j}"] = X[f"radius{j}"] * X.joint2
        Z[f"limit{j}"] = Z[f"travel{j}"] - kitchen
        Z[f"lagged{j}"] = Z[f"limit{j}"] - X[f"idle{j}"]
        Z[f"routegap{j}"] = X[f"road{j}"] - X[f"radius{j}"]
        Z[f"prior{j}"] = X[f"possible{j}"] / (0.008 + X.availability)
    for j, t in enumerate([X.region0, X.region1, X.effective_approach, X.approach]):
        Z[f"cost{j}"] = t * X.joint2
        Z[f"base{j}"] = t * Z["calm_pace"]
        Z[f"ratio{j}"] = Z[f"cost{j}"] / (kitchen.clip(lower=3))
        Z[f"gap{j}"] = Z[f"cost{j}"] - kitchen
        Z[f"prep{j}"] = X.joint0 - np.maximum(kitchen, Z[f"cost{j}"])
        Z[f"part{j}"] = X.joint0 - kitchen - Z[f"cost{j}"] * 0.4
    for mid in (9, 13, 19):
        r = (X.minute - mid * 60) / 65
        Z[f"edge{mid}"] = np.exp(-r * r / 2) * r * (X.minute % 30 - 15) / 15 * X.joint1
    return X.join(pd.DataFrame(Z, index=X.index).astype("float32"))


def timing(A, B, y, seed):
    def scale(X):
        return (17 + 0.8 * X.joint1 + 0.5 * X.joint0).clip(18, 140).to_numpy() / 40

    target = (y - A.anchor3.to_numpy()) / scale(A)
    estimates = []
    for safe in (True, False):
        idx = regular(A) if safe else np.ones(len(A), bool)
        trees = 1550 if safe else 840
        model = CatBoostRegressor(
            iterations=trees,
            learning_rate=0.083,
            depth=6,
            random_seed=seed + 520,
            l2_leaf_reg=4,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
            border_count=96,
            rsm=0.33,
        )
        model.fit(timing_features(A.loc[idx]), target[idx])
        estimates.append(
            B.anchor3.to_numpy() + scale(B) * model.predict(timing_features(B), thread_count=1)
        )
    return np.column_stack(estimates)


def matrices(I, J, seed):
    # Learn geometry once per outer fold. Refit target aggregates on
    # the inner partitions to produce examples for the second stage.
    curve = refine(I)
    fit_crossings(I, curve)
    splits = list(KFold(3, shuffle=True, random_state=seed).split(I))
    A = pd.concat([features(I[p], I[q], curve) for p, q in splits]).loc[I]
    B = features(I, J, curve)
    F = pd.concat([structural(I[p], I[q], curve) for p, q in splits]).loc[I]
    G = structural(I, J, curve)
    assert A.index.equals(F.index) and B.index.equals(G.index)
    return A, B, F, G


def blend_models(B, route, joint, network, mix, short, depth7, arrival):
    """Apply fixed weights selected on development folds, all in minutes."""
    consistent = (
        0.03 * route[:, 2]
        + 0.26 * joint[:, 0]
        + 0.15 * network[:, 0]
        + 0.32 * depth7
        + 0.24 * arrival[:, 0]
    )
    mixed = 0.28 * route[:, 1] + 0.46 * joint[:, 1] + 0.26 * arrival[:, 1]
    frequent = (
        0.33 * mix
        + 0.05 * route[:, 0]
        + 0.24 * route[:, 1]
        + 0.05 * network[:, 1]
        + 0.20 * short[:, 0]
        + 0.13 * short[:, 1]
    )
    return np.where(regular(B), consistent, np.where(B.low > 0.31, frequent, mixed))


def contextual(
    I, J, curve, result, fixed, rate, trip, prediction, left, right, D, delta, air, road, terms, effect
):
    """Use soft assignment to recent drops, allowing overlapping dispatches."""
    from scipy.special import expit

    week = day // 7 % 9
    cycle = group(alias, week)

    def avg(key, val, pad=0, prior=0):
        return (pool(key, I, val[I])[key] + pad * prior) / (pool(key, I, None)[key] + pad + 1e-8)

    # Expected collision frequency for this rating and part of its cycle.
    busy = avg(cycle, lag < 18, 15, avg(alias, lag < 18))
    short = avg(cycle, lag < 30, 18, avg(alias, lag < 30))

    def add_features(tag, *cols):
        for i, c in enumerate(cols):
            result[tag + str(i)] = c[J]

    kitchen = (
        14 + items + 1.5 * cod + effect[0][shop] + raw["kitchen15"] * 2.6 + terms[1][group(food, items)]
    )
    off = prediction[D] - delta
    residual = Y[I] - prediction[I]
    base_ready = expit((12 - off) / (4 + 0.06 * prediction[D]))
    for j, sharp in enumerate([0.40, 0.80]):
        fit = (
            np.exp(-sharp * air - 0.014 * np.maximum(-off, 0) - 0.025 * np.maximum(off, 0)) * base_ready
        )
        fit *= (delta > 0) & (delta < 720)
        fit[0] += ((delta[0] > 0) & (delta[0] < 560)) * 0.04 * np.exp(-11 * busy)
        for h in range(1, len(D)):
            idx = D[h - 1]
            overlap = fit[: len(D) - h, idx]
            fit[h:] *= 1 - 0.98 * overlap / (overlap.sum(0) + 0.002 + 0.05 * busy)
        w = fit / (fit.sum(0) + 0.0001)

        def weighted(a):
            return (w * a).sum(0)

        dist1 = weighted(air)
        time1 = dist1 * rate
        delay = weighted(np.maximum(0, off))
        add_features(
            "traj" + str(j) + "_",
            dist1,
            time1,
            weighted(road),
            delay,
            delay + time1 - kitchen,
            fit.sum(0),
            w[0],
            w.max(0),
            weighted((air - dist1) ** 2),
            weighted(np.maximum(0, off + air * rate - kitchen)),
            weighted(np.maximum(0, air * rate - kitchen)),
            weighted(trip[D]),
            weighted(fixed[D]),
        )
    overlap = prediction[prev] - lag
    slack = kitchen - overlap
    cost = approach * rate
    via = road[0] * rate
    add_features(
        "continuity",
        busy,
        short,
        lag[prev],
        approach[prev],
        raw["kitchen15"][prev],
        raw["busy"][prev],
        overlap,
        slack,
        cost - slack,
        via - slack,
        trip[prev] - lag,
        overlap + overlap[prev].clip(0, 60),
        overlap.clip(0, 60) * busy,
        lag / (prediction[prev].clip(10, 200)),
        kitchen,
        fixed - kitchen,
        cost - kitchen,
        (clock - clock[prev[prev]]) - prediction[prev] - prediction[prev[prev]],
        np.hypot(u - u[prev], v - v[prev]),
        np.hypot(x[prev] - u, y[prev] - v),
        raw["demand30"] / np.maximum(raw["demand60"], 1),
    )
    # Geometry, repeat courier signatures, and clock-by-area traffic.
    dx = x - np.interp(y, grid, curve)
    du = u - np.interp(v, grid, curve)
    add_features(
        "map",
        dx,
        du,
        abs(dx),
        abs(du),
        np.sign(dx) * np.sign(du),
        np.abs(x - u),
        np.abs(y - v),
        np.hypot(x, y),
        np.hypot(u, v),
        np.hypot(x[prev], y[prev]),
        np.hypot(u[prev], v[prev]),
    )
    residual = np.clip(residual, -12, 12)
    rscale = trip[I] / (trip[I] + 16)
    for j, key in enumerate(
        [
            cycle,
            group(cycle, hour // 4),
            group(alias, hour),
            group(alias, minute[prev] // 120),
            group(alias, day % 7),
            group(shop, hour),
            group(src, hour),
            group(veh, minute // 30),
            group(day, minute // 60),
            group(home, left),
            group(alias, x // 4, y // 4),
            group(alias, week, x // 5, y // 5),
            group(shop, weekend),
            group(veh, day),
            group(shop, items, cod),
            group(hour, x // 3, y // 3),
            group(hour, (x + 1.5) // 3, (y + 1.5) // 3),
            group(hour // 2, u // 4, v // 4),
        ]
    ):
        level = pool(key, I, residual) / (pool(key, I, None) + 8)
        slope = pool(key, I, residual * rscale / (trip[I] + 16)) / (pool(key, I, rscale * rscale) + 1.8)
        add_features("context" + str(j) + "_", level[key], slope[key] * trip)
    # Time and location summaries of plausible courier shifts.
    for j, key in enumerate(
        [
            cycle,
            group(alias, hour // 3),
            group(alias, week, hour // 6),
            group(alias, minute[prev] // 180),
        ]
    ):
        mx = avg(key, x, 6, avg(alias, x))
        my = avg(key, y, 6, avg(alias, y))
        add_features(
            "shift" + str(j) + "_",
            np.hypot(x - mx, y - my),
            np.hypot(u[prev] - mx, v[prev] - my),
            avg(key, approach, 6, avg(alias, approach)),
            avg(key, lag < 30, 6, short),
            pool(key, I, None)[key],
        )
    # A separate source can have a different dispatch queue.
    for j, key in enumerate([src, group(src, veh), group(src, x // 4, y // 4), group(x // 3, y // 3)]):
        a = key * 1e6 + clock
        z = np.sort(a)
        pos = z.searchsorted(a)
        add_features("volume" + str(j) + "_", *[pos - z.searchsorted(a - w) for w in (8, 25, 55)])
    return pd.DataFrame(result, index=J).astype("float32")


def strict_inputs(I, J, seed):
    """Re-estimate bank and bridge geometry separately for every inner partition."""

    def batch(idx, q):
        setup()
        curve = refine(idx)
        fit_crossings(idx, curve)
        return enrich(features(idx, q, curve), structural(idx, q, curve, expanded=True))

    train = pd.concat(
        [batch(I[a], I[b]) for a, b in KFold(3, shuffle=True, random_state=seed).split(I)]
    ).loc[I]
    return train, batch(I, J)


def context_model(A, B, y, seed):
    """Estimate residuals on strictly cross-fitted features."""
    # Compact representation of the three previous-order histories.
    original = """src veh age rating items price cod stars food day week minute weekday time_in_slot
    x y u v dist hour meal weekend lag busy prior_hour q last_kitchen sg approach
    standard_trip alternative_fixed alternative_rate alternative_travel alternative_offset
    alternative_prep alternative_diff alternative_risk alternative_free pace_day pace_slot
    cross extra bank bridge side route_ratio cross_time approach_dur estimated_short mix_shift
    mix_weight low high level spread error prior_trip prior_fixed prior_shop prior_items
    effective_approach effective_route prior_ratio speed_adj rcount hcount scount zcount
    kitchen_items kitchen_volume mode_speed unavailable free last prior_diff
    speed100 speed101 speed105 speed106 speed107 speed108 delay1 delay2 delay3 delay4 delay6 delay7 delay8
    anchor3 diff3 diff4 rain_trip home_risk possible0 possible1 possible2 idle0 idle1 idle2 radius1 radius2""".split()
    prefix = (
        "traj",
        "map",
        "shift",
        "continuity",
        "context",
        "volume",
        "region",
        "kernel",
        "joint",
        "local",
        "kitchen",
        "queue",
    )
    cols = [c for c in A if c in original or c.startswith(prefix)]

    def size(X):
        return ((17 + 0.65 * X.joint1 + 0.55 * X.joint0).clip(20, 140).to_numpy() / 37) ** 0.94

    h = regular(A)
    # Pool mixed profiles with downweighting to share information on infrequent features.
    weight = np.where(h, 1, np.where(A.low > 0.31, 0.09, 0.36))
    target = (y - A.anchor3.to_numpy()) / size(A)
    fit = CatBoostRegressor(
        iterations=1600,
        depth=6,
        learning_rate=0.085,
        l2_leaf_reg=4.5,
        random_seed=seed + 1160,
        thread_count=1,
        allow_writing_files=False,
        rsm=0.35,
        border_count=82,
        verbose=False,
    )
    fit.fit(A[cols], target, sample_weight=weight)
    return B.anchor3.to_numpy() + size(B) * fit.predict(B[cols], thread_count=1)


def delayed(A, B, y, seed):
    """Use a second, focused model to calibrate pickup wait and overlapping trips."""

    def features(X):
        K = X.continuity14
        cost = X.joint2 * X.approach
        busy = X.continuity6.clip(0, 60)
        out = {}
        for j, t in enumerate([cost, X.traj0_1, X.traj1_1, X.region6, X.region7]):
            out[f"exp{j}"] = t - K
            out[f"full{j}"] = X.joint0 - np.maximum(K, t)
            out[f"ready{j}"] = X.joint0 - K - 0.18 * t
            out[f"delay{j}"] = busy + 0.5 * t - K
            out[f"expense{j}"] = t / K.clip(lower=6)
        for j, lagged in enumerate([X.lag, X.continuity2, X.elapsed]):
            out[f"expiry{j}"] = np.exp(-lagged / 75) * X.joint2
        out["shift_gap"] = X.shift2_0 - X.shift2_1
        out["shift_dist"] = X.shift1_0 - X.shift1_1
        out["origin_gap"] = X.prior_shop - X.approach
        out["fare"] = X.joint1 / (X.standard_trip + 0.5)
        out["kernel"] = 0.5 * (X.context15_0 + X.context16_0)
        out["density"] = X.volume2_1 / (1 + X.volume0_1)
        out["pressure"] = X.volume3_0 / (1 + X.volume3_2)
        out["cloud"] = X.pace_day * X.pace_slot
        for mid in (9.25, 13.5, 18.8):
            d = X.minute / 60 - mid
            out[f"peak{mid}"] = np.exp(-0.5 * d * d) * d * (X.minute % 30 - 15) * X.joint1
        return X.join(pd.DataFrame(out, index=X.index).astype("float32").add_prefix("ref_"))

    def scale(X):
        return ((15 + 0.42 * X.joint0 + 0.94 * X.joint1).clip(19, 145) / 36).to_numpy()

    idx = regular(A)
    target = (y - A.anchor3.to_numpy()) / scale(A)
    model = CatBoostRegressor(
        iterations=1450,
        depth=6,
        learning_rate=0.09,
        random_seed=seed + 3301,
        l2_leaf_reg=5,
        verbose=False,
        thread_count=1,
        rsm=0.24,
        border_count=86,
        allow_writing_files=False,
    )
    model.fit(features(A.loc[idx]), target[idx])
    return B.anchor3.to_numpy() + scale(B) * model.predict(features(B), thread_count=1)


def groups_model(A, B, y, seed):
    """Model reporting differences caused by shared rating profiles."""

    def features(X):
        chosen = """src veh age rating week minute weekday weekend meal stars items cod food day
          x y u v dist extra cross price lag approach low level spread high error fast_share
          standard_trip alternative_travel alternative_fixed alternative_rate joint0 joint1 joint2
          joint3 joint7 joint8 joint9 kitchen15 delay6 delay7 delay1 delay2 delay3 approach_dur
          approach_route prior_hour prior_fixed prior_trip prior_shop effective_approach
          idle0 radius1 free busy rcount scount hcount mix_weight pace_slot pace_day
          region3 region4 region0 region6 local0 local1 kernel0 kernel1 kernel2
          context0_0 context0_1 context1_0 context1_1 context3_1 context15_0 context16_0
          traj0_0 traj0_3 traj0_6 traj1_0 traj1_3 traj1_6 continuity0 continuity1 continuity2
          continuity3 continuity6 continuity7 continuity8 continuity10 continuity11 continuity14
          continuity15 continuity20 shift0_0 shift0_1 shift0_2 shift0_3 shift0_4
          shift1_0 shift1_1 shift1_3 shift2_0 shift2_1 shift2_3 shift2_4 shift3_0
          volume3_1 volume2_1 volume0_2 map9 map10""".split()
        out = X[chosen].copy()
        out["free_fast"] = X.lag - 0.8 * X.prior_fixed - 0.36 * X.prior_trip
        out["free_slow"] = X.lag - X.prior_fixed - 1.4 * X.prior_trip
        out["shared"] = X.shift0_4 / (X.rcount + 1)
        out["dist_shift"] = X.shift2_0 - X.shift2_1
        out["uncertain"] = X.region14 * X.joint2
        out["expected"] = X.standard_trip * X.low
        out["app_ratio"] = X.approach / (0.5 + X.region0)
        out["speed"] = X.joint1 / (0.5 + X.standard_trip)
        out["traffic"] = X.pace_day * X.pace_slot
        return out

    def scale(X):
        return ((X.standard_trip + 14).clip(12, 115) / 32).to_numpy()

    def offset(X):
        return (0.54 * X.mixture + 0.46 * X.anchor3).to_numpy()

    z = (y - offset(A)) / scale(A)
    use = ~regular(A)

    chosen = (~regular(B)) & (B.low.to_numpy() > 0.31)
    answer = np.zeros(len(B))
    if chosen.any():
        T = B.loc[chosen]
        model = CatBoostRegressor(
            iterations=520,
            depth=4,
            learning_rate=0.064,
            random_seed=seed + 314,
            l2_leaf_reg=9,
            rsm=0.58,
            border_count=64,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        )
        model.fit(features(A.loc[use]), z[use])
        answer[chosen] = offset(T) + scale(T) * model.predict(features(T), ntree_end=520, thread_count=1)
    return answer


def area_correction(A, B, y):
    """Shrink nearby cross-fitted errors toward zero when support is low."""
    from scipy.spatial import cKDTree

    residual = np.clip(y - A.anchor3, -10, 10).to_numpy()
    w = (
        (regular(A) * 0.92 + 0.08)
        * np.clip(29 / (17 + A.standard_trip.to_numpy()), 0.3, 1.4)
        * np.where(A.src == 20, 0.65, 1)
    )

    def estimate(width, km, weekend, count):
        def loc(X):
            angle = X.minute * np.pi / 720
            basis = [X.x / km, X.y / km, np.cos(angle) * 3.82 / width, np.sin(angle) * 3.82 / width]
            if weekend:
                basis.append(X.weekend * 10)
            return np.column_stack(basis)

        tree = cKDTree(loc(A))
        q = loc(B)
        pieces = []
        for start in range(0, len(q), 2500):
            d, j = tree.query(q[start : start + 2500], k=count, distance_upper_bound=2.75)
            j = j.clip(max=len(A) - 1)
            kernel = np.exp(-0.5 * d * d) * w[j]
            pieces.append((kernel * residual[j]).sum(1) / (12 + kernel.sum(1)))
        return np.concatenate(pieces)

    return np.column_stack(
        [
            estimate(1.10, 1.55, False, 90),
            estimate(0.90, 1.1, True, 100),
            estimate(0.55, 1.65, False, 60),
        ]
    )


def reference(I, J, seed):
    A, B, F, G = matrices(I, J, seed)
    labels = Y[I]
    route = baseline(A, B, labels, seed)
    C = enrich(A, F)
    D = enrich(B, G)
    print("Fold", seed - 41, "training residual models", flush=True)
    joint = boosted(C, D, labels, seed)
    network = neural(C, D, labels, seed)
    mix = mixture_prediction(C, D, labels)
    short = variable(C, D, labels, seed)
    depth7 = deep(C, D, labels, seed)
    arrival = timing(C, D, labels, seed)
    pred = blend_models(D, route, joint, network, mix, short, depth7, arrival)
    return pred


def revised(B, p, context, focus, short, area):
    """Development weights fixed before the extra split checks."""
    typical = regular(B)
    frequent = (B.low.to_numpy() > 0.31) & ~typical
    adj = np.clip(1.46 - 0.024 * B.standard_trip.to_numpy(), 0.70, 1.35)
    local = (0.09 * area[:, 0] + 0.27 * area[:, 1] + 0.04 * area[:, 2]) * adj
    regular_pred = p + 0.18 * (context - p) + 0.25 * (focus - p) + local
    mixed_pred = p + 0.25 * (context - p) + 0.22 * area[:, 1]
    frequent_pred = p + 0.53 * (short - p) + 0.29 * area[:, 1]
    result = np.where(typical, regular_pred, np.where(frequent, frequent_pred, mixed_pred))
    return np.column_stack([p, result])


def forecast(I, J, seed):
    setup()
    p = reference(I, J, seed)
    print("Fold", seed - 41, "fitting courier and area corrections", flush=True)
    A, B = strict_inputs(I, J, seed)
    y = Y[I]
    context = context_model(A, B, y, seed)
    focus = delayed(A, B, y, seed)
    short = groups_model(A, B, y, seed)
    area = area_correction(A, B, y)
    return revised(B, p, context, focus, short, area)


def partition(k):
    if k < 5:
        I, V = list(KFold(5, shuffle=True, random_state=42).split(Y))[k]
        return I, V, np.r_[V, np.arange(n, len(d))]
    if k < 7:
        I, V = list(KFold(5, shuffle=True, random_state=917).split(Y))[k - 5]
    else:
        I = np.flatnonzero(day[:n] < 100)
        V = np.flatnonzero(day[:n] >= 100)
    return I, V, V


def run_fold(k):
    from hashlib import sha256

    print("Starting fold", k + 1, flush=True)
    prepare()
    I, V, J = partition(k)
    digest = sha256()
    for path in [Path(__file__), DATA / "train.csv", DATA / "test.csv", DATA / "sample_submission.csv"]:
        digest.update(path.read_bytes())
    folder = ROOT / "runs" / "checkpoints" / digest.hexdigest()[:20]
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"fold_{k+1}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            pred = cache["pred"]
            assert np.array_equal(cache["rows"], J)
        print("Resumed fold", k + 1, flush=True)
    else:
        pred = forecast(I, J, 42 + k)
        assert pred.shape == (len(J), 2) and np.isfinite(pred).all()
        tmp = folder / f"tmp_{k+1}_{os.getpid()}.npz"
        np.savez_compressed(tmp, rows=J, pred=pred)
        tmp.replace(path)
    print(
        "Fold",
        k + 1,
        "reference and revised RMSE",
        np.sqrt(np.mean((Y[V, None] - pred[: len(V)]) ** 2, axis=0)),
        flush=True,
    )
    return V, pred[: len(V)], pred[len(V) :]


def export(results, audit=False):
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    sample = pd.read_csv(DATA / "sample_submission.csv")
    assert list(sample) == ["id", "delivery_minutes"]
    assert test.id.is_unique and sample.id.is_unique and set(test.id) == set(sample.id)
    truth = train.delivery_minutes.to_numpy()
    summaries = []
    forecasts = []
    tables = []
    for k, (idx, valid, forecast_rows) in enumerate(results, 6 if audit else 1):
        assert np.isfinite(valid).all() and valid.shape == (len(idx), 2)
        label = ("last_20_days" if k == 8 else f"fresh_{k-5}") if audit else f"fold_{k}"
        score = np.sqrt(np.mean((truth[idx, None] - valid) ** 2, axis=0))
        summaries.append((label, len(idx), *score))
        if audit:
            continue
        assert forecast_rows.shape == (len(test), 2) and np.isfinite(forecast_rows).all()
        forecasts.append(forecast_rows)
        tables.append(
            pd.DataFrame(
                dict(
                    id=train.id.to_numpy()[idx],
                    fold=k,
                    actual=truth[idx],
                    reference=valid[:, 0],
                    prediction=valid[:, 1],
                ),
                index=idx,
            )
        )
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    if not audit:
        rows = pd.concat(tables).sort_index()
        assert len(forecasts) == 5 and np.array_equal(rows.index, np.arange(len(train)))
        summaries.append(
            (
                "pooled",
                len(rows),
                rmse(rows.actual - rows.reference),
                rmse(rows.actual - rows.prediction),
            )
        )
        rows.to_csv(out / "oof.csv", index=False)
        pred = np.maximum(1, np.mean(forecasts, axis=0)[:, 1])
        sample["delivery_minutes"] = sample.id.map(pd.Series(pred, index=test.id))
        assert np.isfinite(sample.delivery_minutes).all() and (sample.delivery_minutes > 0).all()
        sample.to_csv(out / "submission_v4.csv", index=False, float_format="%.8f")
        print("Saved", out / "submission_v4.csv", flush=True)
    tab = pd.DataFrame(summaries, columns=["split", "orders", "reference_rmse", "revised_rmse"])
    print(tab.to_string(index=False), flush=True)
    tab.to_csv(out / ("audit.csv" if audit else "scores.csv"), index=False)


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(
        description="Train five submission folds or run the separate validation checks."
    )
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 6))
    parser.add_argument(
        "--audit", action="store_true", help="Run two extra shuffled splits and a last-20-day holdout."
    )
    args = parser.parse_args()
    for name in ("train.csv", "test.csv", "sample_submission.csv"):
        if not (DATA / name).is_file():
            parser.error(f"Missing {DATA/name}. Put all three competition CSVs in the same folder.")
    jobs = range(5, 8) if args.audit else range(5)
    if args.workers == 1:
        export(map(run_fold, jobs), args.audit)
    else:
        with ProcessPoolExecutor(args.workers) as executor:
            export(executor.map(run_fold, jobs), args.audit)
