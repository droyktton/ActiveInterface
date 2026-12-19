CXX = nvcc

# Physical and run parameters (override on the command line, e.g. make ANH C4=1.0 TAU=10 Dt=0.01)
TAU?=1.0
MONITOR?=10000
Dt?=0.1
C2?=1.0
C4?=0.0
C6?=0.0
C12?=0.0
MONITORCONF?=100000
TEMP?=0.1

# Optional extra include/library paths (e.g. a non-standard CUDA install or Random123)
# Examples: make ANH EXTRA_FLAGS=-DDOUBLE   (double precision)
#           make ANH INCLUDES="-I/path/to/random123/include" EXTRA_FLAGS=-DRANDOM123
INCLUDES ?=
LDFLAGS ?=
EXTRA_FLAGS ?=

FLAGS = --expt-extended-lambda -lcufft -std=c++17 -arch=sm_75 \
-gencode arch=compute_61,code=sm_61 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_75,code=sm_75 \
-DNOMONITOR $(EXTRA_FLAGS)
PARAMSEW = -DC2=$(C2) -DTAU=$(TAU) -DMONITOR=$(MONITOR) -DNBINS=100 -DDt=$(Dt) -DMONITORCONF=$(MONITORCONF) -DTEMP=$(TEMP)
PARAMSKPZ = -DC2=$(C2) -DKPZ=1.0 -DTAU=$(TAU) -DMONITOR=$(MONITOR) -DNBINS=100 -DDt=$(Dt) -DMONITORCONF=$(MONITORCONF) -DTEMP=$(TEMP)
PARAMSANH = -DC2=$(C2) -DC4=$(C4) -DC6=$(C6) -DTAU=$(TAU) -DMONITOR=$(MONITOR) -DDt=$(Dt) -DMONITORCONF=$(MONITORCONF) -DTEMP=$(TEMP)
PARAMSPUREANH = -DC12=1.0 -DTAU=$(TAU) -DMONITOR=$(MONITOR) -DDt=$(Dt) -DNBINS=100 -DMONITORCONF=$(MONITORCONF) -DTEMP=$(TEMP)
PARAMSALM = -DC2=$(C2) -DC4=$(C4) -DC12=$(C12) -DTAUINFINITO -DMONITOR=$(MONITOR) -DNBINS=100 -DDt=$(Dt) -DMONITORCONF=$(MONITORCONF) -DTEMP=$(TEMP)

.PHONY: EW KPZ ANH ALM STRONGANH clean

EW:
	$(CXX) $(FLAGS) $(PARAMSEW) ew.cu -o activeinterface $(LDFLAGS) $(INCLUDES)

KPZ:
	$(CXX) $(FLAGS) $(PARAMSKPZ) ew.cu -o activeinterface $(LDFLAGS) $(INCLUDES)

ANH:
	$(CXX) $(FLAGS) $(PARAMSANH) ew.cu -o activeinterface $(LDFLAGS) $(INCLUDES)

ALM:
	$(CXX) $(FLAGS) $(PARAMSALM) ew.cu -o activeinterface $(LDFLAGS) $(INCLUDES)

STRONGANH:
	$(CXX) $(FLAGS) $(PARAMSPUREANH) ew.cu -o activeinterface $(LDFLAGS) $(INCLUDES)

clean:
	rm -f activeinterface
