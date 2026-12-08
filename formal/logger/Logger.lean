import LoggerData
set_option maxRecDepth 16384
set_option maxHeartbeats 4000000
namespace JevBushLogger

def inputs : List (List Nat) := [0,1,63,4294967294,4294967295].flatMap fun w =>
  (List.range 65).flatMap fun d => [0,1].map fun s => [w,d,s]
def accepted (r : List Nat) : Bool := r[1]! < 64 && r[2]! == 0

theorem fullCoverage : domain = inputs ∧ rows.map (List.take 3) = domain := by decide
theorem admission : ∀ r ∈ rows, r[3]! = (if accepted r then 1 else 0) := by decide
theorem publicationCounter : ∀ r ∈ rows,
  r[4]! = (r[0]! + if accepted r then 1 else 0) % 4294967296 := by decide
theorem slotBinding : ∀ r ∈ rows,
  r[5]! = (if accepted r then r[0]! % 64 else 64) := by decide
theorem fifoCopies : ∀ r ∈ rows,
  r[6]! = r[1]! + (if accepted r then 1 else 0) ∧ r[7]! = 1 := by decide
theorem publicationEdges : edges = 15 ∧ seen = 15 ∧ order = 3 ∧ uintMax = 4294967295 := by decide

-- A bounded queue never spans a complete counter cycle. These arithmetic facts
-- cover arbitrary positions; the finite C observations are separate evidence.
theorem modularOccupancy (r d m : Nat) (hr : r < m) (hd : d < m) :
  (((r+d)%m)+m-r)%m=d := by
  by_cases h : r+d < m
  · rw [Nat.mod_eq_of_lt h]
    have he : r+d+m-r = d+m := by omega
    rw [he, Nat.add_mod_right, Nat.mod_eq_of_lt hd]
  · have hm : m ≤ r+d := by omega
    rw [Nat.mod_eq_sub_mod hm]
    have hs : r+d-m < m := by omega
    rw [Nat.mod_eq_of_lt hs]
    have he : r+d-m+m-r = d := by omega
    rw [he, Nat.mod_eq_of_lt hd]
theorem slotIdentity (x c m : Nat) (h : c ∣ m) : (x%m)%c=x%c :=
  Nat.mod_mod_of_dvd x h
theorem liveSlotsDistinct (r d c : Nat) (hr : r<c) (hd : d<c) (positive : 0<d) :
  (r+d)%c ≠ r := by
  by_cases h : r+d<c
  · rw [Nat.mod_eq_of_lt h]
    omega
  · have hc : c ≤ r+d := by omega
    rw [Nat.mod_eq_sub_mod hc]
    have hs : r+d-c<c := by omega
    rw [Nat.mod_eq_of_lt hs]
    omega
theorem capacityStep (d c : Nat) (h : d<c) : d+1≤c ∧ d+1-1=d :=
  ⟨Nat.succ_le_of_lt h, Nat.add_sub_cancel d 1⟩
theorem productionDivides : 64 ∣ 4294967296 := by decide

#print axioms fullCoverage
#print axioms admission
#print axioms publicationCounter
#print axioms slotBinding
#print axioms fifoCopies
#print axioms publicationEdges
#print axioms modularOccupancy
#print axioms slotIdentity
#print axioms liveSlotsDistinct
#print axioms capacityStep
#print axioms productionDivides
end JevBushLogger
