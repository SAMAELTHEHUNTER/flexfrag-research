package plugin

import (
	"encoding/json"
	"os"
	"reflect"
	"strconv"
	"strings"
	"testing"

	simontype "github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/type"
	"github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/utils"
)

type flexfragGridRequest struct {
	CPU      int64  `json:"cpu_millicores"`
	GPU      int64  `json:"gpu_milli"`
	Replicas int    `json:"replicas"`
	GPUType  string `json:"gpu_type"`
}

func (r flexfragGridRequest) native() simontype.PodResource {
	return simontype.PodResource{MilliCpu: r.CPU, MilliGpu: r.GPU, GpuNumber: r.Replicas, GpuType: r.GPUType}
}

type flexfragGridCase struct {
	ID   string `json:"case_id"`
	Node struct {
		ID      string  `json:"node_id"`
		CPU     int64   `json:"free_cpu_millicores"`
		GPUs    []int64 `json:"free_gpu_milli"`
		GPUType string  `json:"gpu_type"`
	} `json:"node"`
	Request flexfragGridRequest `json:"request"`
	History []struct {
		Request     flexfragGridRequest `json:"request"`
		Probability float64             `json:"probability"`
	} `json:"history"`
}

func TestFlexFragFGDGrid(t *testing.T) {
	data, err := os.ReadFile(os.Getenv("FLEXFRAG_FGD_GRID_INPUT"))
	if err != nil {
		t.Fatal(err)
	}
	var input struct {
		Protocol string             `json:"protocol_id"`
		Cases    []flexfragGridCase `json:"cases"`
	}
	if err = json.Unmarshal(data, &input); err != nil {
		t.Fatal(err)
	}
	if input.Protocol != "fgd-component-grid-v1" || len(input.Cases) != 2000 {
		t.Fatal("wrong frozen grid protocol")
	}
	for _, c := range input.Cases {
		node := simontype.NodeResource{NodeName: c.Node.ID, MilliCpuLeft: c.Node.CPU,
			MilliCpuCapacity: 4000, MilliGpuLeftList: append([]int64(nil), c.Node.GPUs...),
			GpuNumber: len(c.Node.GPUs), GpuType: c.Node.GPUType}
		pod := c.Request.native()
		history := simontype.TargetPodList{}
		for _, h := range c.History {
			history = append(history, simontype.TargetPod{TargetPodResource: h.Request.native(), Percentage: h.Probability})
		}
		before := node.Copy()
		initialFrag := utils.NodeGpuShareFragAmountScore(node, history)
		// These are helper preconditions, not the complete Kubernetes filter stack.
		eligible := node.MilliCpuLeft >= pod.MilliCpu && utils.IsNodeAccessibleToPod(node, pod) && utils.CanNodeHostPodOnGpuMemory(node, pod)
		var score *int64
		var gpuIDs *string
		var afterFrag *float64
		if eligible {
			value, ids := calculateGpuShareFragExtendScore(node, pod, &history)
			score = &value
			gpuIDs = &ids
			after := node.Copy()
			after.MilliCpuLeft -= pod.MilliCpu
			for _, id := range strings.Split(ids, "-") {
				index, e := strconv.Atoi(id)
				if e != nil || index < 0 || index >= len(after.MilliGpuLeftList) {
					t.Fatalf("bad GPU index for %s", c.ID)
				}
				after.MilliGpuLeftList[index] -= pod.MilliGpu
			}
			frag := utils.NodeGpuShareFragAmountScore(after, history)
			afterFrag = &frag
		}
		if !reflect.DeepEqual(node, before) {
			t.Fatalf("input mutated for %s", c.ID)
		}
		row := map[string]interface{}{"case_id": c.ID, "eligible": eligible, "score": score,
			"gpu_ids": gpuIDs, "fragmentation_before_milli": initialFrag, "fragmentation_after_milli": afterFrag}
		encoded, e := json.Marshal(row)
		if e != nil {
			t.Fatal(e)
		}
		t.Log("FLEXFRAG_FGD_GRID_ROW:" + string(encoded))
	}
}
