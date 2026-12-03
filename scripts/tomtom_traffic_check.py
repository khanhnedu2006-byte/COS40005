"""Kiểm tra TomTom trả thời gian theo dữ liệu kẹt xe REALTIME hay LỊCH SỬ.

Người phụ trách: Nguyen Nam Khanh
Chạy:  python scripts/tomtom_traffic_check.py              (8 chặng × 3 request = 24 request)
       python scripts/tomtom_traffic_check.py --repeat 3 --interval 600   (gọi lại "bây giờ" 3 lần, cách 10 phút)
Ghi:   reports/tomtom_traffic_check.csv

Mỗi chặng gọi cùng một tuyến (xe buýt 12 × 2,5 × 3,6 m, không vùng tránh) theo 3 cách:
  now      departAt = bây giờ        → TomTom trộn kẹt xe realtime + lịch sử
  history  departAt = giờ này tuần sau → chỉ còn hồ sơ tốc độ lịch sử (quá xa để dùng realtime)
  free     traffic=false              → đường trống
và yêu cầu computeTravelTimeFor=all để TomTom tách sẵn: noTraffic / historicTraffic / liveTrafficIncidents.
So thêm với od_matrix.csv (dữ liệu nhóm đã lấy, departAt = thứ Tư ≥ 2 ngày tới) cùng khung giờ.
API key đọc từ .env, không in ra màn hình.
"""
import argparse
import csv
import datetime as dt
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "configs"))
sys.path.insert(0, str(ROOT / "src"))
from fetch_routes import BUS_DIMENSIONS, HTTP_HEADERS, ORIGIN_HEADING, load_points, read_api_key  # noqa: E402

VN = dt.timezone(dt.timedelta(hours=7))
# Chặng thử: nội thành, qua cầu, ra biển, đi xa (mã điểm trong configs)
LEGS = [("H01", "P001"), ("P001", "H04"), ("H03", "P013"), ("H04", "H02"),
        ("P005", "P041"), ("H01", "H04"), ("H02", "H03"), ("H01", "H05")]


def slot_now(t):
    m = t.hour * 60 + t.minute
    if 5 * 60 <= m < 10 * 60 + 30: return "morning"
    if m < 12 * 60 and m >= 10 * 60 + 30: return "ban_noon"
    if 12 * 60 <= m < 16 * 60 + 30: return "afternoon"
    if 16 * 60 + 30 <= m < 19 * 60: return "ban_evening"
    return "night"


def call(key, a, b, depart=None, traffic=True):
    p = {"key": key, "travelMode": "bus", "routeType": "fastest", "traffic": "true" if traffic else "false",
         "computeTravelTimeFor": "all", **BUS_DIMENSIONS}
    if depart:
        p["departAt"] = depart
    if a["id"] in ORIGIN_HEADING:
        p["vehicleHeading"] = ORIGIN_HEADING[a["id"]]
    url = (f"https://api.tomtom.com/routing/1/calculateRoute/{a['lat']},{a['lon']}:{b['lat']},{b['lon']}/json?"
           + urllib.parse.urlencode(p))
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HTTP_HEADERS), timeout=30) as r:
                s = json.loads(r.read().decode("utf-8"))["routes"][0]["summary"]
                return {k: s.get(k) for k in ("travelTimeInSeconds", "trafficDelayInSeconds", "lengthInMeters",
                                              "noTrafficTravelTimeInSeconds", "historicTrafficTravelTimeInSeconds",
                                              "liveTrafficIncidentsTravelTimeInSeconds")}
        except Exception as e:  # noqa: BLE001
            msg = str(e).replace(key, "***")
            print(f"  lỗi {a['id']}→{b['id']} lần {attempt + 1}: {msg}")
            time.sleep(2)
    return None


def stored_times(slot):
    f = ROOT / "data" / "final" / "od_matrix.csv"
    if not f.exists():
        return {}
    with open(f, encoding="utf-8-sig") as fh:
        return {(r["from_id"], r["to_id"]): int(float(r["duration_s"]))
                for r in csv.DictReader(fh) if r["slot"] == slot and r["feasible"] == "1"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1, help="số lần gọi lại 'now' để xem thời gian có đổi theo phút không")
    ap.add_argument("--interval", type=int, default=600, help="giây giữa các lần gọi lại")
    args = ap.parse_args()
    key = read_api_key("TOMTOM_API_KEY")
    pts = {p["id"]: p for p in load_points(include_test=True)}
    rows = []
    for rep in range(args.repeat):
        now = dt.datetime.now(VN)
        slot = slot_now(now)
        week = (now + dt.timedelta(days=7)).replace(second=0, microsecond=0)
        stored = stored_times(slot)
        print(f"\nLần {rep + 1}: {now:%Y-%m-%d %H:%M} (khung {slot})")
        print(f"{'chặng':<12}{'now':>7}{'history':>9}{'free':>7}{'od_matrix':>11}  "
              f"{'live-only':>10}{'histor.':>9}{'delay':>7}   (phút)")
        for fa, fb in LEGS:
            a, b = pts[fa], pts[fb]
            r_now = call(key, a, b, depart="now")
            r_his = call(key, a, b, depart=week.isoformat())
            r_free = call(key, a, b, traffic=False)
            if not (r_now and r_his and r_free):
                continue
            m = lambda s: round(s / 60, 1) if s is not None else None
            row = {"run": rep + 1, "time": now.isoformat(timespec="minutes"), "slot": slot, "leg": f"{fa}->{fb}",
                   "now_s": r_now["travelTimeInSeconds"], "history_nextweek_s": r_his["travelTimeInSeconds"],
                   "free_s": r_free["travelTimeInSeconds"], "od_matrix_s": stored.get((fa, fb)),
                   "now_live_incidents_s": r_now["liveTrafficIncidentsTravelTimeInSeconds"],
                   "now_historic_s": r_now["historicTrafficTravelTimeInSeconds"],
                   "now_no_traffic_s": r_now["noTrafficTravelTimeInSeconds"],
                   "now_delay_s": r_now["trafficDelayInSeconds"], "history_delay_s": r_his["trafficDelayInSeconds"],
                   "now_len_m": r_now["lengthInMeters"], "history_len_m": r_his["lengthInMeters"]}
            rows.append(row)
            print(f"{row['leg']:<12}{m(row['now_s']):>7}{m(row['history_nextweek_s']):>9}{m(row['free_s']):>7}"
                  f"{str(m(row['od_matrix_s'])):>11}  {str(m(row['now_live_incidents_s'])):>10}"
                  f"{str(m(row['now_historic_s'])):>9}{m(row['now_delay_s']):>7}")
            time.sleep(0.3)
        if rep + 1 < args.repeat:
            time.sleep(args.interval)
    out = ROOT / "reports" / "tomtom_traffic_check.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\nĐã ghi {out} ({len(rows)} dòng)")
    print("Cách đọc: now ≠ history (cùng giờ, cùng tuyến) hoặc now đổi giữa các lần gọi → có dùng realtime;"
          " delay = 0 ở mọi chặng → TomTom không có dữ liệu kẹt xe cho đoạn đó.")
