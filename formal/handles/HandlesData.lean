-- Generated from the real C provider by tools/formal/handles.py; do not edit.
import Std
namespace JevBushHandles
def modelCloseDomain : List (List Nat) := [[0], [1], [2]]
def modelClose : List (List Nat) := [[0, 0, 0], [1, 33, 1], [2, 33, 1]]
def modelLoadDomain : List (List Nat) := [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]]
def modelLoad : List (List Nat) := [[0, 0, 0, 1], [0, 1, 3, 2], [1, 0, 33, 1], [1, 1, 33, 1], [2, 0, 33, 2], [2, 1, 33, 2]]
def sessionCreateDomain : List (List Nat) := [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2], [2, 0], [2, 1], [2, 2]]
def sessionCreate : List (List Nat) := [[0, 0, 34, 0, 0, 0], [0, 1, 34, 0, 0, 0], [0, 2, 34, 0, 0, 0], [1, 0, 0, 1, 1, 2], [1, 1, 5, 0, 0, 0], [1, 2, 5, 0, 0, 0], [2, 0, 34, 0, 0, 0], [2, 1, 34, 0, 0, 0], [2, 2, 34, 0, 0, 0]]
def sessionCloseDomain : List (List Nat) := [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]]
def sessionClose : List (List Nat) := [[0, 0, 0, 0, 0, 2], [0, 1, 0, 0, 0, 2], [1, 0, 33, 1, 1, 0], [1, 1, 33, 1, 1, 0], [2, 0, 33, 1, 1, 0], [2, 1, 33, 1, 1, 0]]
def clearCacheDomain : List (List Nat) := [[0], [1]]
def clearCache : List (List Nat) := [[0, 0, 1, 0], [1, 33, 0, 1]]
def sessionInfoDomain : List (List Nat) := [[0], [1]]
def sessionInfo : List (List Nat) := [[0, 1], [1, 2]]
def requestCreateDomain : List (List Nat) := [[0], [1], [2]]
def requestCreate : List (List Nat) := [[0, 0, 1, 1, 2], [1, 5, 0, 0, 0], [2, 5, 0, 0, 0]]
def requestCloseDomain : List (List Nat) := [[0], [1], [2], [3], [4]]
def requestClose : List (List Nat) := [[0, 0, 0, 0, 2], [1, 33, 1, 1, 0], [2, 0, 0, 0, 2], [3, 0, 0, 0, 2], [4, 0, 0, 0, 2]]
def composition : List Nat := [33, 33, 33, 0, 33, 0, 0, 1, 1, 0]
def unchargeRace : List Nat := [33, 0, 1]
def epilogueClose : List Nat := [33, 0, 1]
def clearRace : List Nat := [0, 33, 0, 0]
end JevBushHandles
