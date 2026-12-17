// Port of homr/staff_regions.py.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { type MultiStaff, type Staff } from './model';

const overlapsHorizontally = (s: Staff, o: Staff): boolean => !(o.minX > s.maxX || s.minX > o.maxX);

export class StaffRegions {
  staffs: Staff[];
  constructor(rows: MultiStaff[]) { this.staffs = rows.flatMap((r) => r.staffs); }

  startOfClosestStaffAbove(s: Staff): number {
    const above = this.staffs.filter((o) => o.minY < s.minY && overlapsHorizontally(s, o)).map((o) => o.maxY);
    return above.length ? Math.max(...above) : 0;
  }

  startOfClosestStaffBelow(s: Staff): number {
    const below = this.staffs.filter((o) => o.maxY > s.maxY && overlapsHorizontally(s, o)).map((o) => o.minY);
    return below.length ? Math.min(...below) : 1e12;
  }
}
