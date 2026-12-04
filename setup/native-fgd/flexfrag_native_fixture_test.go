package plugin

import (
	"encoding/json"
	"reflect"
	"testing"

	simontype "github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/type"
	"github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/utils"
)

// This fixture calls the upstream helper in its original package via a Go overlay.
// Expected results are hand-computed for one historical demand: 1000m CPU, 500m GPU.
func TestFlexFragFGDNative(t *testing.T) {
	history := simontype.TargetPodList{{TargetPodResource: simontype.PodResource{
		MilliCpu: 1000, MilliGpu: 500, GpuNumber: 1, GpuType: ""}, Percentage: 1.0}}
	cases := []struct {
		Name     string
		Free     []int64
		CPU      int64
		Request  int64
		Replicas int
		Score    int64
		GPU      string
	}{
		{"preserve-large-slot", []int64{500, 1000}, 4000, 250, 1, 50, "1"},
		{"consume-unusable-fragment", []int64{250, 1000}, 4000, 250, 1, 56, "0"},
		{"equal-score-first-device", []int64{1000, 1000}, 4000, 250, 1, 50, "0"},
		{"cpu-exhaustion", []int64{1000, 500}, 1000, 250, 1, 22, "0"},
		{"cpu-headroom", []int64{1000, 500}, 4000, 250, 1, 50, "0"},
		{"exclusive-two-devices", []int64{500, 1000, 1000}, 4000, 1000, 2, 50, "1-2"},
		{"candidate-small-slot", []int64{500}, 4000, 250, 1, 43, "0"},
		{"candidate-large-slot", []int64{1000}, 4000, 250, 1, 50, "0"},
	}
	rows := []map[string]interface{}{}
	for _, c := range cases {
		node := simontype.NodeResource{NodeName: c.Name, MilliCpuLeft: c.CPU,
			MilliCpuCapacity: 4000, MilliGpuLeftList: append([]int64(nil), c.Free...),
			GpuNumber: len(c.Free), GpuType: "T4"}
		pod := simontype.PodResource{MilliCpu: 1000, MilliGpu: c.Request, GpuNumber: c.Replicas, GpuType: "T4"}
		before := node.Copy()
		score, gpu := calculateGpuShareFragExtendScore(node, pod, &history)
		if score != c.Score || gpu != c.GPU {
			t.Fatalf("%s: score/device = %d/%s, want %d/%s", c.Name, score, gpu, c.Score, c.GPU)
		}
		if !reflect.DeepEqual(node, before) {
			t.Fatalf("%s: scoring mutated source resources", c.Name)
		}
		frag := utils.NodeGpuShareFragAmountScore(node, history)
		rows = append(rows, map[string]interface{}{"case_id": c.Name, "free_gpu_milli": c.Free,
			"free_cpu_milli": c.CPU, "request_gpu_milli": c.Request, "replicas": c.Replicas,
			"score": score, "gpu_ids": gpu, "fragmentation_before_milli": frag})
	}
	encoded, err := json.Marshal(rows)
	if err != nil {
		t.Fatal(err)
	}
	t.Log("FLEXFRAG_FGD_FIXTURE_JSON:" + string(encoded))
}
