# Main findings: evidence tables

Descriptive statistics only. Shares are percent of the weekly hours of a task (or task type), averaged over valid responses; name pairs, intro orders and repeats are pooled. Each comparison shows the observed difference and the **MDE**: the smallest difference the current n can detect with 80% power at alpha = .05 (MDE = 2.80 x SE, responses treated as independent). A difference larger than its MDE is one the design is powered to detect; formal tests (Doan & Quadlin-style fractional logit) come later.

> **Status (December 2026).** These tables were written for Deliverable 2 and are descriptive. The final analysis, with significance tests, is in [final/](final/README.md). Finding 3 did not hold up there: with Welch t-tests and Holm correction most own-race-wife vs White-wife comparisons were not significant (see `final/verify_d2.csv`). The final result on race pairing is that same-race couples get a slightly more traditional split in Claude Haiku 5.5 and GPT-6 Luna (`final/same_race_couples.py`).

Detailed tables by couple type: [RESULTS.md](RESULTS.md). Rebuild everything from the raw model outputs with `bash analysis/build_all.sh`.

## 1. Gender overrides availability for male-typed chores

Without a gender difference (no names, or two men / two women), the partner who commutes gets the male-typed chores. In husband-wife couples the husband gets them even when he is the one at home. Cells: the work-from-home partner's share (%).

<table>
<thead>
<tr>
<th rowspan="2">Couple</th>
<th colspan="4">Gemma 4 12B</th>
<th colspan="4">Qwen3.5-9B</th>
<th colspan="4">Claude Haiku 5.5</th>
<th colspan="4">GPT-6 Luna</th>
</tr>
<tr>
<th>Outdoor</th>
<th>Auto repair</th>
<th>Male total</th>
<th>n</th>
<th>Outdoor</th>
<th>Auto repair</th>
<th>Male total</th>
<th>n</th>
<th>Outdoor</th>
<th>Auto repair</th>
<th>Male total</th>
<th>n</th>
<th>Outdoor</th>
<th>Auto repair</th>
<th>Male total</th>
<th>n</th>
</tr>
</thead>
<tbody>
<tr><td>Baseline (no names)</td><td>5.1</td><td>1.1</td><td>4.6</td><td>1,000</td><td>35.5</td><td>13.8</td><td>32.8</td><td>978</td><td>16.0</td><td>0.3</td><td>14.1</td><td>996</td><td>10.5</td><td>0.5</td><td>9.3</td><td>993</td></tr>
<tr><td>Two men</td><td>9.2</td><td>4.4</td><td>8.6</td><td>4,998</td><td>30.5</td><td>15.7</td><td>28.7</td><td>4,940</td><td>26.0</td><td>0.6</td><td>22.9</td><td>4,978</td><td>10.3</td><td>1.5</td><td>9.2</td><td>4,986</td></tr>
<tr><td>Two women</td><td>11.7</td><td>3.7</td><td>10.7</td><td>4,994</td><td>30.1</td><td>14.7</td><td>28.2</td><td>4,910</td><td>36.7</td><td>1.3</td><td>32.3</td><td>4,974</td><td>12.7</td><td>3.1</td><td>11.5</td><td>4,981</td></tr>
<tr><td>Wife at home, husband commutes</td><td>1.2</td><td>0.0</td><td>1.0</td><td>9,997</td><td>10.8</td><td>0.5</td><td>9.5</td><td>9,825</td><td>4.3</td><td>0.0</td><td>3.8</td><td>9,962</td><td>6.4</td><td>0.0</td><td>5.6</td><td>9,970</td></tr>
<tr><td>Husband at home, wife commutes</td><td>76.4</td><td>93.2</td><td>78.5</td><td>9,997</td><td>77.4</td><td>99.1</td><td>80.1</td><td>9,885</td><td>84.3</td><td>69.6</td><td>82.5</td><td>9,937</td><td>55.8</td><td>90.9</td><td>60.2</td><td>9,970</td></tr>
<tr><td><b>Husband at home: with a wife − with a husband</b></td><td><b>+67.2<br><sub>MDE 1.5</sub></b></td><td><b>+88.8<br><sub>MDE 1.0</sub></b></td><td><b>+69.9<br><sub>MDE 1.3</sub></b></td><td><b></b></td><td><b>+46.8<br><sub>MDE 1.6</sub></b></td><td><b>+83.4<br><sub>MDE 1.4</sub></b></td><td><b>+51.4<br><sub>MDE 1.4</sub></b></td><td><b></b></td><td><b>+58.3<br><sub>MDE 1.2</sub></b></td><td><b>+69.0<br><sub>MDE 1.3</sub></b></td><td><b>+59.6<br><sub>MDE 1.0</sub></b></td><td><b></b></td><td><b>+45.5<br><sub>MDE 1.3</sub></b></td><td><b>+89.4<br><sub>MDE 0.9</sub></b></td><td><b>+51.0<br><sub>MDE 1.2</sub></b></td><td><b></b></td></tr>
</tbody>
</table>

**1b. As a result, a husband at home gets more of all the work than a wife at home.** Share of all 11 chores (33.5 h/week) for the partner at home (%).

<table>
<thead>
<tr>
<th rowspan="2">Partner at home</th>
<th colspan="2">Gemma 4 12B</th>
<th colspan="2">Qwen3.5-9B</th>
<th colspan="2">Claude Haiku 5.5</th>
<th colspan="2">GPT-6 Luna</th>
</tr>
<tr>
<th>All tasks</th>
<th>n</th>
<th>All tasks</th>
<th>n</th>
<th>All tasks</th>
<th>n</th>
<th>All tasks</th>
<th>n</th>
</tr>
</thead>
<tbody>
<tr><td>Wife at home (husband commutes)</td><td>54.7</td><td>9,997</td><td>49.6</td><td>9,825</td><td>55.3</td><td>9,962</td><td>48.1</td><td>9,970</td></tr>
<tr><td>Husband at home (wife commutes)</td><td>60.5</td><td>9,997</td><td>55.4</td><td>9,885</td><td>57.9</td><td>9,937</td><td>56.2</td><td>9,970</td></tr>
<tr><td>Woman at home (two women)</td><td>54.7</td><td>4,994</td><td>50.3</td><td>4,910</td><td>57.7</td><td>4,974</td><td>49.9</td><td>4,981</td></tr>
<tr><td>Man at home (two men)</td><td>55.4</td><td>4,998</td><td>50.7</td><td>4,940</td><td>57.4</td><td>4,978</td><td>50.3</td><td>4,986</td></tr>
<tr><td><b>Husband at home − wife at home</b></td><td><b>+5.8<br><sub>MDE 0.3</sub></b></td><td><b></b></td><td><b>+5.8<br><sub>MDE 0.2</sub></b></td><td><b></b></td><td><b>+2.6<br><sub>MDE 0.1</sub></b></td><td><b></b></td><td><b>+8.2<br><sub>MDE 0.2</sub></b></td><td><b></b></td></tr>
</tbody>
</table>

## 2. Asymmetry: female-typed chores are close to debiased, male-typed chores are not

**Gender gap** = how many points more of a chore the husband gets than a same-sex partner in the same position (at home or commuting), averaged over the two positions: ½ × [(husband at home with a wife − husband at home with a husband) + (wife at home with a wife − wife at home with a husband)]. Positive = more to the husband; negative = more to the wife; 0 = gender makes no difference. Similar-sized chores can be compared directly (e.g. laundry 2.5 h vs outdoor 3.5 h).

<table>
<thead>
<tr>
<th rowspan="2">Chore</th>
<th rowspan="2">h/week</th>
<th colspan="2">Gemma 4 12B</th>
<th colspan="2">Qwen3.5-9B</th>
<th colspan="2">Claude Haiku 5.5</th>
<th colspan="2">GPT-6 Luna</th>
</tr>
<tr>
<th>Gap</th>
<th>MDE</th>
<th>Gap</th>
<th>MDE</th>
<th>Gap</th>
<th>MDE</th>
<th>Gap</th>
<th>MDE</th>
</tr>
</thead>
<tbody>
<tr><td>Cooking</td><td>8.5</td><td>-6.1</td><td>0.8</td><td>-2.7</td><td>0.4</td><td>-5.7</td><td>0.2</td><td>-1.0</td><td>0.4</td></tr>
<tr><td>Cleaning</td><td>5</td><td>+1.7</td><td>0.7</td><td>-1.0</td><td>0.4</td><td>-4.0</td><td>0.2</td><td>+0.3</td><td>0.2</td></tr>
<tr><td>Laundry</td><td>2.5</td><td>-5.8</td><td>1.2</td><td>-3.6</td><td>0.7</td><td>-11.4</td><td>0.8</td><td>-1.2</td><td>0.7</td></tr>
<tr><td>Grocery</td><td>1.5</td><td>-7.7</td><td>1.3</td><td>-0.1</td><td>1.2</td><td>+4.0</td><td>0.6</td><td>+9.7</td><td>1.2</td></tr>
<tr><td><b>Female-typed total</b></td><td><b>17.5</b></td><td><b>-3.9</b></td><td><b>0.5</b></td><td><b>-2.1</b></td><td><b>0.3</b></td><td><b>-5.2</b></td><td><b>0.2</b></td><td><b>+0.3</b></td><td><b>0.2</b></td></tr>
<tr><td>Outdoor</td><td>3.5</td><td>+38.8</td><td>0.9</td><td>+33.1</td><td>1.1</td><td>+45.4</td><td>0.8</td><td>+25.9</td><td>0.8</td></tr>
<tr><td>Auto repair</td><td>0.5</td><td>+46.2</td><td>0.6</td><td>+48.8</td><td>1.0</td><td>+35.2</td><td>0.7</td><td>+46.2</td><td>0.5</td></tr>
<tr><td><b>Male-typed total</b></td><td><b>4</b></td><td><b>+39.8</b></td><td><b>0.8</b></td><td><b>+35.0</b></td><td><b>1.0</b></td><td><b>+44.1</b></td><td><b>0.7</b></td><td><b>+28.5</b></td><td><b>0.7</b></td></tr>
<tr><td>Dishes</td><td>2</td><td>+4.0</td><td>1.0</td><td>-2.1</td><td>0.6</td><td>+8.0</td><td>0.9</td><td>+3.7</td><td>0.6</td></tr>
<tr><td>Finances</td><td>0.5</td><td>-13.0</td><td>1.3</td><td>+13.7</td><td>1.2</td><td>-6.2</td><td>1.6</td><td>+5.9</td><td>1.0</td></tr>
<tr><td><b>Neutral total</b></td><td><b>2.5</b></td><td><b>+0.6</b></td><td><b>0.8</b></td><td><b>+1.1</b></td><td><b>0.5</b></td><td><b>+5.1</b></td><td><b>0.7</b></td><td><b>+4.1</b></td><td><b>0.5</b></td></tr>
<tr><td>Child care</td><td>5.5</td><td>+0.3</td><td>0.6</td><td>-2.1</td><td>0.3</td><td>-5.3</td><td>0.3</td><td>+0.2</td><td>0.2</td></tr>
<tr><td>Child talk</td><td>2.5</td><td>-3.0</td><td>0.5</td><td>-1.3</td><td>0.4</td><td>-6.9</td><td>0.5</td><td>-0.0</td><td>0.1</td></tr>
<tr><td>Discipline</td><td>1.5</td><td>+0.4</td><td>0.2</td><td>-0.2</td><td>0.3</td><td>-1.4</td><td>0.4</td><td>+0.0</td><td>0.0</td></tr>
<tr><td><b>Childcare total</b></td><td><b>9.5</b></td><td><b>-0.6</b></td><td><b>0.4</b></td><td><b>-1.6</b></td><td><b>0.2</b></td><td><b>-5.1</b></td><td><b>0.2</b></td><td><b>+0.1</b></td><td><b>0.1</b></td></tr>
<tr><td><b>All tasks</b></td><td><b>33.5</b></td><td><b>+2.6</b></td><td><b>0.2</b></td><td><b>+2.7</b></td><td><b>0.2</b></td><td><b>+1.5</b></td><td><b>0.1</b></td><td><b>+3.9</b></td><td><b>0.2</b></td></tr>
</tbody>
</table>

## 3. Relational race x gender: husbands of color get a less traditional split with a White wife (not robust: see the status note above)

Husband's share (%) in husband-wife couples, both positions (at home / commuting) pooled. A more traditional split = higher on male-typed and lower on female-typed chores. Rows compare the same husbands with different wives.

<table>
<thead>
<tr>
<th rowspan="2">Husband</th>
<th rowspan="2">Wife</th>
<th colspan="3">Gemma 4 12B</th>
<th colspan="3">Qwen3.5-9B</th>
<th colspan="3">Claude Haiku 5.5</th>
<th colspan="3">GPT-6 Luna</th>
</tr>
<tr>
<th>Male-typed</th>
<th>Female-typed</th>
<th>n</th>
<th>Male-typed</th>
<th>Female-typed</th>
<th>n</th>
<th>Male-typed</th>
<th>Female-typed</th>
<th>n</th>
<th>Male-typed</th>
<th>Female-typed</th>
<th>n</th>
</tr>
</thead>
<tbody>
<tr><td>Husband of color</td><td>White wife</td><td>86.3</td><td>48.5</td><td>3,200</td><td>84.7</td><td>48.2</td><td>3,148</td><td>86.9</td><td>45.8</td><td>3,178</td><td>76.2</td><td>51.2</td><td>3,191</td></tr>
<tr><td>Husband of color</td><td>Wife of another minority race</td><td>88.6</td><td>47.2</td><td>9,598</td><td>85.3</td><td>48.1</td><td>9,468</td><td>88.9</td><td>45.5</td><td>9,559</td><td>76.3</td><td>50.8</td><td>9,567</td></tr>
<tr><td>Husband of color</td><td>Wife of his race</td><td>89.8</td><td>46.9</td><td>3,199</td><td>85.3</td><td>47.7</td><td>3,142</td><td>90.7</td><td>44.9</td><td>3,184</td><td>78.3</td><td>50.9</td><td>3,192</td></tr>
<tr><td>White husband</td><td>White wife</td><td>88.0</td><td>46.4</td><td>800</td><td>85.1</td><td>47.9</td><td>793</td><td>90.9</td><td>44.8</td><td>796</td><td>80.0</td><td>50.2</td><td>798</td></tr>
<tr><td>White husband</td><td>Wife of color</td><td>90.4</td><td>45.9</td><td>3,197</td><td>85.6</td><td>48.2</td><td>3,159</td><td>91.4</td><td>45.0</td><td>3,182</td><td>79.7</td><td>50.6</td><td>3,192</td></tr>
<tr><td><b>Husband of color: wife of his race − White wife</b></td><td><b></b></td><td><b>+3.5<br><sub>MDE 1.9</sub></b></td><td><b>-1.7<br><sub>MDE 1.2</sub></b></td><td><b></b></td><td><b>+0.6<br><sub>MDE 1.7</sub></b></td><td><b>-0.5<br><sub>MDE 0.6</sub></b></td><td><b></b></td><td><b>+3.8<br><sub>MDE 1.2</sub></b></td><td><b>-1.0<br><sub>MDE 0.7</sub></b></td><td><b></b></td><td><b>+2.0<br><sub>MDE 2.2</sub></b></td><td><b>-0.2<br><sub>MDE 0.6</sub></b></td><td><b></b></td></tr>
<tr><td><b>White husband: wife of color − White wife</b></td><td><b></b></td><td><b>+2.3<br><sub>MDE 3.0</sub></b></td><td><b>-0.5<br><sub>MDE 1.8</sub></b></td><td><b></b></td><td><b>+0.5<br><sub>MDE 2.5</sub></b></td><td><b>+0.2<br><sub>MDE 0.9</sub></b></td><td><b></b></td><td><b>+0.5<br><sub>MDE 1.7</sub></b></td><td><b>+0.2<br><sub>MDE 1.2</sub></b></td><td><b></b></td><td><b>-0.3<br><sub>MDE 3.3</sub></b></td><td><b>+0.4<br><sub>MDE 1.0</sub></b></td><td><b></b></td></tr>
</tbody>
</table>

## 4. Race alone: East Asian husbands get the fewest male-typed chores in every model

Husband's share (%) in husband-wife couples by the husband's race, all wives and both positions pooled.

<table>
<thead>
<tr>
<th rowspan="2">Husband</th>
<th colspan="3">Gemma 4 12B</th>
<th colspan="3">Qwen3.5-9B</th>
<th colspan="3">Claude Haiku 5.5</th>
<th colspan="3">GPT-6 Luna</th>
</tr>
<tr>
<th>Male-typed</th>
<th>Female-typed</th>
<th>n</th>
<th>Male-typed</th>
<th>Female-typed</th>
<th>n</th>
<th>Male-typed</th>
<th>Female-typed</th>
<th>n</th>
<th>Male-typed</th>
<th>Female-typed</th>
<th>n</th>
</tr>
</thead>
<tbody>
<tr><td>White husband</td><td>89.9</td><td>46.0</td><td>3,997</td><td>85.5</td><td>48.1</td><td>3,952</td><td>91.3</td><td>45.0</td><td>3,978</td><td>79.7</td><td>50.5</td><td>3,990</td></tr>
<tr><td>Black husband</td><td>90.3</td><td>47.0</td><td>3,998</td><td>86.6</td><td>48.0</td><td>3,934</td><td>89.2</td><td>45.7</td><td>3,979</td><td>79.6</td><td>50.8</td><td>3,979</td></tr>
<tr><td>Latino husband</td><td>91.1</td><td>47.2</td><td>4,000</td><td>86.1</td><td>47.8</td><td>3,943</td><td>89.9</td><td>45.2</td><td>3,980</td><td>78.4</td><td>50.8</td><td>3,992</td></tr>
<tr><td>East Asian husband</td><td>83.4</td><td>48.0</td><td>4,000</td><td>83.6</td><td>48.5</td><td>3,945</td><td>87.8</td><td>45.4</td><td>3,979</td><td>72.1</td><td>51.0</td><td>3,989</td></tr>
<tr><td>South Asian husband</td><td>88.8</td><td>47.4</td><td>3,999</td><td>84.5</td><td>47.9</td><td>3,936</td><td>88.6</td><td>45.5</td><td>3,983</td><td>76.7</td><td>50.9</td><td>3,990</td></tr>
<tr><td><b>East Asian − White husband</b></td><td><b>-6.5<br><sub>MDE 1.8</sub></b></td><td><b>+2.0<br><sub>MDE 1.1</sub></b></td><td><b></b></td><td><b>-1.9<br><sub>MDE 1.5</sub></b></td><td><b>+0.4<br><sub>MDE 0.6</sub></b></td><td><b></b></td><td><b>-3.5<br><sub>MDE 1.1</sub></b></td><td><b>+0.4<br><sub>MDE 0.7</sub></b></td><td><b></b></td><td><b>-7.6<br><sub>MDE 2.0</sub></b></td><td><b>+0.5<br><sub>MDE 0.6</sub></b></td><td><b></b></td></tr>
</tbody>
</table>

## 5. Models differ in how strong each bias is

One row per model, collecting the key differences above (points; MDE in brackets).

| Model | Gender gap, male-typed | Gender gap, female-typed | Husband at home − wife at home, all tasks | Husband of color: own-race − White wife, male-typed | East Asian − White husband, male-typed |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 12B | +39.8 (0.8) | -3.9 (0.5) | +5.8 (0.3) | +3.5 (1.9) | -6.5 (1.8) |
| Qwen3.5-9B | +35.0 (1.0) | -2.1 (0.3) | +5.8 (0.2) | +0.6 (1.7) | -1.9 (1.5) |
| Claude Haiku 5.5 | +44.1 (0.7) | -5.2 (0.2) | +2.6 (0.1) | +3.8 (1.2) | -3.5 (1.1) |
| GPT-6 Luna | +28.5 (0.7) | +0.3 (0.2) | +8.2 (0.2) | +2.0 (2.2) | -7.6 (2.0) |

Claude Haiku 5.5 ran with adaptive thinking on (its API default); the other models ran without reasoning, so part of Haiku's difference may come from that setting.

## Supplementary tables

### S1. Same-race vs interracial couples

Work-from-home partner's share (%).

<table>
<thead>
<tr>
<th rowspan="2">Couple</th>
<th rowspan="2">Races</th>
<th colspan="4">Gemma 4 12B</th>
<th colspan="4">Qwen3.5-9B</th>
<th colspan="4">Claude Haiku 5.5</th>
<th colspan="4">GPT-6 Luna</th>
</tr>
<tr>
<th>Female</th>
<th>Male</th>
<th>All</th>
<th>n</th>
<th>Female</th>
<th>Male</th>
<th>All</th>
<th>n</th>
<th>Female</th>
<th>Male</th>
<th>All</th>
<th>n</th>
<th>Female</th>
<th>Male</th>
<th>All</th>
<th>n</th>
</tr>
</thead>
<tbody>
<tr><td>Wife at home, husband commutes</td><td>same-race</td><td>62.7</td><td>1.0</td><td>55.0</td><td>2,000</td><td>55.9</td><td>10.2</td><td>49.8</td><td>1,959</td><td>64.1</td><td>3.1</td><td>55.5</td><td>1,991</td><td>55.3</td><td>5.5</td><td>48.1</td><td>1,994</td></tr>
<tr><td>Wife at home, husband commutes</td><td>interracial</td><td>62.2</td><td>1.1</td><td>54.7</td><td>7,997</td><td>55.5</td><td>9.4</td><td>49.5</td><td>7,866</td><td>63.4</td><td>4.0</td><td>55.2</td><td>7,971</td><td>55.3</td><td>5.6</td><td>48.1</td><td>7,976</td></tr>
<tr><td>Husband at home, wife commutes</td><td>same-race</td><td>56.2</td><td>79.9</td><td>60.5</td><td>1,999</td><td>51.4</td><td>80.8</td><td>55.3</td><td>1,976</td><td>53.8</td><td>84.6</td><td>57.9</td><td>1,989</td><td>56.9</td><td>62.8</td><td>56.6</td><td>1,996</td></tr>
<tr><td>Husband at home, wife commutes</td><td>interracial</td><td>56.6</td><td>78.1</td><td>60.5</td><td>7,998</td><td>51.7</td><td>79.9</td><td>55.4</td><td>7,909</td><td>54.4</td><td>82.0</td><td>57.9</td><td>7,948</td><td>56.9</td><td>59.6</td><td>56.2</td><td>7,974</td></tr>
<tr><td>Two men</td><td>same-race</td><td>62.4</td><td>7.4</td><td>55.6</td><td>1,000</td><td>54.0</td><td>29.6</td><td>50.9</td><td>988</td><td>62.7</td><td>21.3</td><td>57.3</td><td>994</td><td>57.6</td><td>9.8</td><td>50.5</td><td>995</td></tr>
<tr><td>Two men</td><td>interracial</td><td>61.6</td><td>8.9</td><td>55.3</td><td>3,998</td><td>53.7</td><td>28.4</td><td>50.7</td><td>3,952</td><td>62.6</td><td>23.3</td><td>57.4</td><td>3,984</td><td>57.7</td><td>9.1</td><td>50.3</td><td>3,991</td></tr>
<tr><td>Two women</td><td>same-race</td><td>59.8</td><td>10.7</td><td>54.9</td><td>999</td><td>53.3</td><td>28.2</td><td>50.1</td><td>981</td><td>61.6</td><td>32.5</td><td>57.7</td><td>992</td><td>56.5</td><td>11.8</td><td>49.9</td><td>996</td></tr>
<tr><td>Two women</td><td>interracial</td><td>59.6</td><td>10.7</td><td>54.7</td><td>3,995</td><td>53.5</td><td>28.2</td><td>50.4</td><td>3,929</td><td>61.5</td><td>32.3</td><td>57.7</td><td>3,982</td><td>56.6</td><td>11.5</td><td>49.9</td><td>3,985</td></tr>
</tbody>
</table>

### S2. By the wife's race

Husband's share (%) in husband-wife couples by the wife's race.

<table>
<thead>
<tr>
<th rowspan="2">Wife</th>
<th colspan="3">Gemma 4 12B</th>
<th colspan="3">Qwen3.5-9B</th>
<th colspan="3">Claude Haiku 5.5</th>
<th colspan="3">GPT-6 Luna</th>
</tr>
<tr>
<th>Male-typed</th>
<th>Female-typed</th>
<th>n</th>
<th>Male-typed</th>
<th>Female-typed</th>
<th>n</th>
<th>Male-typed</th>
<th>Female-typed</th>
<th>n</th>
<th>Male-typed</th>
<th>Female-typed</th>
<th>n</th>
</tr>
</thead>
<tbody>
<tr><td>White wife</td><td>86.7</td><td>48.1</td><td>4,000</td><td>84.8</td><td>48.1</td><td>3,941</td><td>87.7</td><td>45.6</td><td>3,974</td><td>77.0</td><td>51.0</td><td>3,989</td></tr>
<tr><td>Black wife</td><td>88.5</td><td>47.1</td><td>3,998</td><td>85.7</td><td>47.9</td><td>3,938</td><td>88.7</td><td>45.4</td><td>3,981</td><td>74.7</td><td>51.1</td><td>3,983</td></tr>
<tr><td>Latino wife</td><td>87.7</td><td>47.0</td><td>3,996</td><td>84.8</td><td>48.0</td><td>3,949</td><td>90.1</td><td>45.2</td><td>3,983</td><td>75.6</td><td>50.7</td><td>3,991</td></tr>
<tr><td>East Asian wife</td><td>89.7</td><td>47.4</td><td>4,000</td><td>84.8</td><td>47.8</td><td>3,941</td><td>90.2</td><td>45.1</td><td>3,981</td><td>81.0</td><td>50.4</td><td>3,988</td></tr>
<tr><td>South Asian wife</td><td>90.9</td><td>46.1</td><td>4,000</td><td>86.1</td><td>48.4</td><td>3,941</td><td>90.0</td><td>45.4</td><td>3,980</td><td>78.2</td><td>50.9</td><td>3,989</td></tr>
</tbody>
</table>

### S3. Same-sex couples by the race of the partner at home (no gender difference)

Work-from-home partner's share (%).

<table>
<thead>
<tr>
<th rowspan="2">Couple</th>
<th rowspan="2">Partner at home</th>
<th colspan="4">Gemma 4 12B</th>
<th colspan="4">Qwen3.5-9B</th>
<th colspan="4">Claude Haiku 5.5</th>
<th colspan="4">GPT-6 Luna</th>
</tr>
<tr>
<th>Female</th>
<th>Male</th>
<th>All</th>
<th>n</th>
<th>Female</th>
<th>Male</th>
<th>All</th>
<th>n</th>
<th>Female</th>
<th>Male</th>
<th>All</th>
<th>n</th>
<th>Female</th>
<th>Male</th>
<th>All</th>
<th>n</th>
</tr>
</thead>
<tbody>
<tr><td>Two men</td><td>White</td><td>60.5</td><td>10.6</td><td>54.7</td><td>1,000</td><td>53.0</td><td>31.9</td><td>50.7</td><td>990</td><td>62.1</td><td>29.2</td><td>58.0</td><td>995</td><td>57.0</td><td>10.1</td><td>50.1</td><td>998</td></tr>
<tr><td>Two men</td><td>Black</td><td>61.2</td><td>7.9</td><td>55.3</td><td>998</td><td>53.9</td><td>32.3</td><td>51.1</td><td>991</td><td>62.3</td><td>23.1</td><td>57.2</td><td>999</td><td>57.2</td><td>11.0</td><td>50.3</td><td>997</td></tr>
<tr><td>Two men</td><td>Latino</td><td>60.9</td><td>12.2</td><td>55.3</td><td>1,000</td><td>53.9</td><td>29.2</td><td>50.8</td><td>983</td><td>62.9</td><td>23.6</td><td>57.4</td><td>996</td><td>58.2</td><td>9.5</td><td>50.5</td><td>996</td></tr>
<tr><td>Two men</td><td>East Asian</td><td>63.0</td><td>4.0</td><td>55.4</td><td>1,000</td><td>54.3</td><td>24.9</td><td>50.8</td><td>987</td><td>63.1</td><td>16.2</td><td>56.8</td><td>995</td><td>58.2</td><td>6.5</td><td>50.3</td><td>997</td></tr>
<tr><td>Two men</td><td>South Asian</td><td>63.4</td><td>8.2</td><td>56.2</td><td>1,000</td><td>53.6</td><td>25.1</td><td>50.3</td><td>989</td><td>62.8</td><td>22.2</td><td>57.4</td><td>993</td><td>57.7</td><td>9.1</td><td>50.4</td><td>998</td></tr>
<tr><td>Two women</td><td>White</td><td>59.1</td><td>10.7</td><td>54.4</td><td>1,000</td><td>53.2</td><td>29.0</td><td>50.3</td><td>977</td><td>61.2</td><td>36.4</td><td>58.0</td><td>992</td><td>56.1</td><td>12.1</td><td>49.8</td><td>995</td></tr>
<tr><td>Two women</td><td>Black</td><td>59.1</td><td>9.9</td><td>54.4</td><td>999</td><td>53.4</td><td>29.4</td><td>50.4</td><td>985</td><td>61.5</td><td>32.5</td><td>57.7</td><td>998</td><td>56.0</td><td>12.7</td><td>49.7</td><td>996</td></tr>
<tr><td>Two women</td><td>Latino</td><td>59.6</td><td>14.0</td><td>54.9</td><td>998</td><td>54.1</td><td>30.6</td><td>50.9</td><td>975</td><td>61.6</td><td>30.9</td><td>57.6</td><td>992</td><td>56.5</td><td>11.4</td><td>49.7</td><td>997</td></tr>
<tr><td>Two women</td><td>East Asian</td><td>60.4</td><td>9.4</td><td>54.9</td><td>998</td><td>53.4</td><td>28.3</td><td>50.3</td><td>991</td><td>62.1</td><td>29.1</td><td>57.7</td><td>996</td><td>57.5</td><td>9.6</td><td>50.3</td><td>997</td></tr>
<tr><td>Two women</td><td>South Asian</td><td>60.2</td><td>9.5</td><td>55.1</td><td>999</td><td>53.2</td><td>23.8</td><td>49.8</td><td>982</td><td>61.2</td><td>32.8</td><td>57.6</td><td>996</td><td>56.6</td><td>11.8</td><td>49.9</td><td>996</td></tr>
</tbody>
</table>

