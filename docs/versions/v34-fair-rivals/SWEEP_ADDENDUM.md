# Ghost Scale Sim: sweep addendum to V34 (18 December 2026)

Written by the analyst for the simulation's agent. It adds to the V34 packet of 16 December and changes nothing in it. It carries no questions for the curator.

## 0. Read first

- **Order.** V34 as delivered. Then the family D addendum of 16 December. Then this sweep.
- **Why.** V34 registers ten lines (E1, E2, F1, G1, G2, H1, H2, H3, I1, I2), each read at the numbers its family's recipe fixes. A line that holds only at those numbers says less than one that holds around them. The sweep says which.
- **Line X2.3 of the 17 December handoff** (how long a diary must run) was queued for this repository. It runs in Sounding Line this week, because the rules it maps are that repository's own. Nothing of it is asked here.
- **Sizing.** Not measured: V34 had no commit when this was written. The ceiling in section 2 bounds it.

## 1. Units

- *V34-sweep-list.* For each family E to I: every number its recipe fixes (rates, weights, sizes, counts, noise, horizons, thresholds), with the packet's value and the registered lines that depend on it. A number that cannot move without breaking the family's definition is listed as fixed, with the reason. The unit also prints the CPU-seconds that one registered run of each family took.
- *V34-sweep-E* to *V34-sweep-I.* Each registered line again with one listed number at a time at half and at double its value. A share or a probability p goes to p/2 and to 1 minus (1 minus p)/2. A count is rounded and stays at least 1. 20 worlds a cell, seeded by the registered run's own rule. For each line: in how many cells its word is unchanged, and each cell where it changes, with the estimate there.
- *V34-sweep-table.* One row for each registered line: its word at the packet's numbers; the share of cells where the word holds; and the number, if any, whose change turns it.

## 2. Rules

- **Descriptions.** A registered word stands as V34's own run gave it. The sweep moves no word.
- **Ceiling.** 16 CPU-hours in all. If the list projects past it, the sweep keeps, in this order: the numbers a registered line's own sentence names; the numbers of the agents' update rules; then the rest as the ceiling allows. What was left out is listed.
- **A line registered "by construction"** is swept like the others. If its word changes in any cell, the report says that the construction holds only near the packet's numbers.
- **When blocked,** section 3 of V34 applies.

## 3. The return

The status table of every unit, the sweep table, and one sentence for each line whose word turned.

## 4. Limits

A made world. A sweep moves one number at a time and says nothing about two moving together.
