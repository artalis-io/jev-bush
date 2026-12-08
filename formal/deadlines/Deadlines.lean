import DeadlinesData
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000
namespace JevBushDeadlines
def stage (k : Nat) := k%4
def cause (k : Nat) := if k/4%2=0 then 2 else 1
def closeFailed (k : Nat) := k/8%2
def detached (k : Nat) := k/16%2
-- A late stop may be discarded only when native success won the seal race.
def settled (k : Nat) := if stage k<2 then cause k else if closeFailed k=1 then 3 else 0
theorem fullCoverage : schedules.map (fun r=>r[0]!)=List.range 64 ∧
  races.map (fun r=>r[0]!)=List.range 7 ∧ arithmetic.map (fun r=>r[0]!)=List.range 147 ∧
  (∀ r∈schedules, r.length=11) ∧ (∀ r∈races, r.length=6) ∧
  (∀ r∈arithmetic, r.length=3) := by decide
theorem settlement : ∀ r∈schedules,
  r[1]! = settled r[0]! ∧ r[2]! = (if stage r[0]! = 0 then 0 else 1) ∧
  r[3]! = (if stage r[0]! = 1 then 1 else 0) := by decide
theorem cleanupAndReuse : ∀ r∈schedules,
  r[4]! = 1-closeFailed r[0]! ∧ r[5]! = 1 ∧
  r[6]! = (if detached r[0]! = 1 ∧ closeFailed r[0]! = 0 then 0 else 1) ∧
  r[7]! = 1 ∧ r[8]! = 1 ∧ r[9]! = 1 ∧ r[10]! = r[2]! := by decide
-- Emit keeps a complete result whatever stop it sees; the terminal reason
-- decides. A stop that lost the seal race to success is discarded (rows 0-1);
-- one accepted before the seal keeps its cause over the kept result (2-3);
-- a late stop after a failed run keeps its cause (4-5); a deadline seen by
-- emit decides although the result is kept (6). Native never reports a
-- cancellation the core did not request.
def raceTooLate (k : Nat) := if k<2 ∨ k=4 ∨ k=5 then 1 else 0
def raceReason (k : Nat) := if k<2 then 0 else if k%2=0 then 2 else 1
def raceKept (k : Nat) := if k=4 ∨ k=5 then 0 else 1
theorem raceSettlement : ∀ r∈races,
  r[1]! = raceTooLate r[0]! ∧ r[2]! = raceReason r[0]! ∧ r[3]! = 0 ∧ r[4]! = 1 ∧
  r[5]! = raceKept r[0]! := by decide
def maximum : Nat := 18446744073709551615
def now (k : Nat) : Nat := [0,1,1000,maximum-101,maximum-100,maximum-1,maximum][k/21]!
def wait (k : Nat) : Nat := [1,100,maximum][k/7%3]!
def cutoff (k : Nat) : Nat := [0,1,1000,now k,now k-1,min maximum (now k+1),maximum][k%7]!
def admissible (k : Nat) : Bool := now k>0 && cutoff k>now k && now k+wait k<=maximum
theorem arithmeticAdmission : ∀ r∈arithmetic,
  r[1]! = (if admissible r[0]! then 1 else 0) ∧
  r[2]! = (if admissible r[0]! then min (now r[0]!+wait r[0]!) (cutoff r[0]!) else 0) := by decide
theorem absoluteBound (n w d m : Nat) (space:w<=m-n) (clock:n<=m) :
  n+w<=m ∧ min (n+w) d<=d := by
  constructor
  · omega
  · exact Nat.min_le_right _ _
theorem futureQueue (n w d : Nat) (positive:w>0) (future:d>n) :
  min (n+w) d>n := by omega
def transportNow (k : Nat) : Nat := [0,1,1000,maximum-22,maximum-21,maximum-1,maximum][k/5]!
def transportWait (k : Nat) : Nat := [0,1,20,2147483647,4294967295][k%5]!
theorem transportArithmetic : transport.map (fun r=>r[0]!)=List.range 35 ∧
  (∀ r∈transport, r.length=5 ∧ r[1]! = transportNow r[0]! ∧ r[2]! = transportWait r[0]! ∧
    r[3]! = (if transportWait r[0]!>0 ∧ transportNow r[0]!+transportWait r[0]!+1<=maximum then 1 else 0) ∧
    r[4]! = (if transportWait r[0]!>0 ∧ transportNow r[0]!+transportWait r[0]!+1<=maximum
             then transportNow r[0]!+transportWait r[0]!+1 else 0)) := by decide
-- Duration comparisons require equally paced monotonic clocks. Sample the outer
-- clock after recording start; the extra integer tick forbids early expiration.
theorem transportStrictlyLater (start sample wait : Nat) (ordered : start≤sample) :
  start+wait*1000000 < (sample/1000000+wait+1)*1000000 := by omega
-- jb-serve's durations, read from serve.c, serve_options.c and transport.c:
-- the transport timeout is the serving deadline plus margin milliseconds; the
-- serving deadline is deadline_ms * scale nanoseconds; every admissible
-- deadline option leaves the timeout within the transport's limit.
def margin : Nat := durations[0]!
def scale : Nat := durations[1]!
def deadlineCap : Nat := durations[2]!
def timeoutLimit : Nat := durations[3]!
theorem durationsBound : durations.length = 4 ∧ scale = 1000000 ∧ margin ≥ 2000 ∧
  deadlineCap + margin ≤ timeoutLimit ∧ timeoutLimit = 2147483647 := by decide
theorem timeoutRepresentable (d : Nat) (option : d ≤ deadlineCap) :
  0 < d+margin ∧ d+margin ≤ timeoutLimit := by
  obtain ⟨_, _, positive, room, _⟩ := durationsBound
  exact ⟨Nat.lt_of_lt_of_le (by decide) (Nat.le_trans positive (Nat.le_add_left _ _)),
    Nat.le_trans (Nat.add_le_add_right option _) room⟩
-- The stronger ordering Jev Bush needs: the cutoff of the timeout
-- deadline_ms + margin trails the serving deadline by more than margin ms.
theorem transportTrailsDeadline (start sample d : Nat) (ordered : start≤sample) :
  start+d*scale+margin*scale < (sample/scale+(d+margin)+1)*scale := by
  have h : scale = 1000000 := by decide
  rw [h]
  omega
#print axioms fullCoverage
#print axioms settlement
#print axioms cleanupAndReuse
#print axioms raceSettlement
#print axioms arithmeticAdmission
#print axioms absoluteBound
#print axioms futureQueue
#print axioms transportArithmetic
#print axioms transportStrictlyLater
#print axioms durationsBound
#print axioms timeoutRepresentable
#print axioms transportTrailsDeadline
end JevBushDeadlines
