import dearpygui.dearpygui as dpg
import numpy, json, csv, os

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (numpy.float32, numpy.float64)):
            return float(obj)
        return super().default(obj)

class BatCalls(): 
    """Annotation information on bat call, uses numpy rather than pandas for speed"""
    
    def __init__(self, parentSelf):
        self.SpeciesNames = parentSelf.SpeciesNames
        self.SpeciesLanguage = parentSelf.SpeciesLanguage
        self.CallTypes = parentSelf.CallTypes
        self.LatinIdx = dict(zip(self.SpeciesNames["Latin"], self.SpeciesNames.index)) 
        self.CallsNP = None
        self.parent = parentSelf
        
    def fromCSV(self, callsCsvPath):
        """"Load annotation information from BatDetect2 classifier CSV file"""
        if not os.path.isfile(callsCsvPath):
            raise ValueError(f"fromCSV FILE DOES NOT EXIST {callsCsvPath}")
        with open(callsCsvPath, mode ='r')as file:
            csvLines = csv.reader(file)
            summaryDict = {}; arr = []
            i = 0;
            for row in csvLines: 
                if i>0 and len(row) > 7: # first line column titles
                    species = row[6]
                    if species == "Barbastellus barbastellus": species = "Barbastella barbastellus" #batdetect2 latin error
                    id = self.LatinIdx[species]; p1 = float(row[1]); p2 = float(row[7])
                    if len(row) > 8: 
                        ct = self.CallTypes.index(row[8])
                    else: ct = 0
                    arr.append([id, float(row[2]), float(row[3]), float(row[5])/1000, float(row[4])/1000, p1, p2, ct])
                    # no call type / event in standard CSV
                    prob = p1 * p2
                    idct = id * len(self.CallTypes) + ct
                    if idct in summaryDict:
                        min = summaryDict[idct][1]; max = summaryDict[idct][2];
                        if prob < min: min = prob
                        if prob > max: max = prob
                        summaryDict[idct] = [summaryDict[idct][0]+1, min, max]
                    else:
                        summaryDict[idct] = [1, prob, prob] 
                i += 1
        summary = ""
        for idct, val in summaryDict.items():
            id, ct = divmod(idct, len(self.CallTypes))
            species = self.SpeciesNames.loc[id][self.SpeciesLanguage]
            callType = ""
            if ct > 0: callType = '-' + self.CallTypes[ct]
            if val[0] == 1: summary += f"{species}{callType} 1 call {val[1]:.0%}, "
            else: summary += f"{species}{callType} {val[0]} calls {val[2]:.0%}-{val[1]:.0%}, "
        self.CallsNP = numpy.array(arr, dtype='f')
        return summary

    def DisplayAnnotations(self, plot, minT, maxT):
        """"Displays annotations on a spectrogram as a label"""
        dpg.delete_item(plot, children_only=True, slot=0) # remove annotations
        bestSpecies = ""; bestProb = 0
        exception = ""
        if self.CallsNP is not None and self.CallsNP.shape[0] > 0:
            i = 0; abbrev= ""
            calls = self.CallsNP[numpy.where((self.CallsNP[:,1] > minT) & (self.CallsNP[:,2] < maxT) )]
            if len(calls) < 50:
                #print(f"DisplayAnnotations {minT=} {maxT=} {calls=} {self.CallsNP[:,1]=}")
                for call in calls:
                    id=int(call[0]); t1=call[1]; t2=call[2]; f1=call[3]; f2=call[4]; p1 = call[5]; p2 = call[6]; ct = int(call[7])
                    #print(f"DisplayAnnotations {id=} {t1=} {t2=} {f1=} {f2=} {p1=} {p2=} {ct=}")
                    if t2 - t1 < 0.01: t = t2 # end of FM calls
                    else: t = (t1 + t2) / 2 # mid way long or constant frequency calls 
                        
                    if self.SpeciesLanguage is not None:
                        species =  self.SpeciesNames.loc[id][self.SpeciesLanguage]
                        if p1 * p2 < 0.3: species += '?'
                        if p1 * p2 > bestProb:
                            bestSpecies = species
                            bestProb = p1 * p2
                        if ct > 0: l = species.replace(" ","\n") + '\n' + self.CallTypes[ct]
                        else: l = species.replace(" ","\n")

                        if t1 > minT:
                            if t2 > maxT: break
                            if self.parent.EditMode == "Train":
                                ann = dpg.add_plot_annotation(parent=plot, label="+", default_value=(t1, f1), offset=(0, 0), color=[0, 0, 0, 0])
                                ann = dpg.add_plot_annotation(parent=plot, label="+", default_value=(t2, f1), offset=(0, 0), color=[0, 0, 0, 0])
                                ann = dpg.add_plot_annotation(parent=plot, label="+", default_value=(t1, f2), offset=(0, 0), color=[0, 0, 0, 0])
                                ann = dpg.add_plot_annotation(parent=plot, label="+", default_value=(t2, f2), offset=(0, 0), color=[0, 0, 0, 0])                            

                            if i % 2 == 0: #same frequency = alternate rows of labels
                                ann = dpg.add_plot_annotation(parent=plot, label=l, default_value=(t, f1), offset=(0, 30), color=[150, 150, 150, 128])
                            else:
                                ann = dpg.add_plot_annotation(parent=plot, label=l, default_value=(t, f1), offset=(0, 45), color=[150, 150, 150, 128])
                            i = i +1
                        #print(f"DisplayAnnotations added {i} plot_annotations")
            else:
                exception = f"{len(calls)} calls - Too many to label"
        return bestSpecies, exception
        
    def SaveAnnotations(self, minT, maxT, csvFilePath, audioFilename):
        """Saves annotation file for displayed calls"""
        if len(self.CallsNP) == 0: calls = self.CallsNP # needed for training on noise files
        else:
            calls = self.CallsNP[numpy.where((self.CallsNP[:,1] > minT) & (self.CallsNP[:,2] < maxT) )]
            calls[:, 1] -= minT
            calls[:, 2] -= minT
        self.toCSV(csvFilePath, calls=calls)

    def TruncateCalls(self, maxT):
        """Truncates annotations"""
        indices = numpy.where(self.CallsNP[:, 1] < maxT)[0]
        print(f"TruncateCalls {len(indices)=} {self.CallsNP.shape=}")
        self.CallsNP = self.CallsNP[indices]
        print(f"TruncateCalls {self.CallsNP.shape=}")
        
    def fromJSON(self, filepath):
        """"Load annotation information from a JSON file in format that the BatDetect2 uses for traiing models"""
        print(f"fromJSON {filepath=}")
        with open(filepath, 'r') as file:
            jsonData = json.load(file)
            self.CallsNP = None
            audioFile = jsonData['id']
            duration = jsonData['duration']
            for call in jsonData['annotation']:
                id = self.LatinIdx[call["class"]]; ct = self.CallTypes.index(call["event"]); t1 = float(call["start_time"]); t2 = float(call["end_time"]); 
                f1 = float(call["low_freq"])/1000; f2 = float(call["high_freq"])/1000; p1 = float(call["det_prob"]); p2 = float(call["class_prob"])
                if self.CallsNP is None: 
                    self.CallsNP = numpy.array([[ id, t1, t2, f1, f2, p1, p2, ct]], dtype=numpy.float32) 
                else:
                    self.CallsNP = numpy.append(self.CallsNP, numpy.array([[ id, t1, t2, f1, f2, p1, p2, ct]], dtype=numpy.float32), axis=0)
        return audioFile, duration
                
    def toJSON(self, callsJsonPath, calls=None, audioFile=None, duration=None):
        """"Save annotation information to a JSON file in format that the BatDetect2 uses for traiing models"""
        print(f"toJSON {callsJsonPath=}")
        annotationValues = []
        maxId = ""; maxIdProb = 0.0
        if calls is None: calls = self.CallsNP
        if audioFile is None: audioFile = self.parent.file
        if duration is None: audioFile = self.parent.duration
        if calls is not None:
            for call in calls:
                id = self.SpeciesNames["Latin"][int(call[0])]; t1=f"{call[1]:.4f}"; t2=f"{call[2]:.4f}"; f1=f"{call[3]*1000:.0f}"
                f2=f"{call[4]*1000:.0f}"; p1 = f"{call[5]:.3f}"; idProb = call[6]; p2 = f"{idProb:.3f}"; ct = self.CallTypes[int(call[7])]
                annotationValues.append({'start_time': float(t1), 'end_time': float(t2), 'low_freq': float(f1), 'high_freq': float(f2), 'class': id, 'class_prob': float(p2), 'det_prob': float(p1), 'individual': '-1', 'event': ct})
                if idProb > maxIdProb: 
                    maxIdProb = idProb
                    maxId = id
        thisdict = {"annotated": True, "annotation": annotationValues, "class_name": maxId, "duration":  duration, "id": audioFile, "issued": False, "notes": "Automatically generated.", "time_exp": 1}
        with open(callsJsonPath, "w") as jsonfile:
            json.dump(thisdict, jsonfile, indent=2, sort_keys=True, cls=NumpyEncoder)

    def toCSV(self, csvFilePath, calls=None):
        """"Save annotation information to BatDetect2 classifier CSV file, after manual editing"""
        print(f"toCSV {csvFilePath=}")
        data = [['id','det_prob','start_time','end_time','high_freq','low_freq','class','class_prob','event']]
        n = 0
        summaryDict = {}
        if calls is None: calls = self.CallsNP
        if calls is not None:
            for call in calls:
                s = self.SpeciesNames["Latin"][int(call[0])]; t1=f"{call[1]:.4f}"; t2=f"{call[2]:.4f}"; f1=f"{call[3]*1000:.0f}"
                f2=f"{call[4]*1000:.0f}"; p1 = f"{call[5]:.3f}"; p2 = f"{call[6]:.3f}"; ct = self.CallTypes[int(call[7])]
                data.append([n, float(p1), float(t1), float(t2), float(f2), float(f1), s, float(p2), ct])
                n += 1
                id = int(call[0])
                idct = id * len(self.CallTypes) + int(call[7])
                prob = call[5] * call[6]
                if idct in summaryDict:
                    min = summaryDict[idct][1]; max = summaryDict[idct][2];
                    if prob < min: min = prob
                    if prob > max: max = prob
                    summaryDict[idct] = [summaryDict[idct][0]+1, min, max]
                else:
                    summaryDict[idct] = [1, prob, prob]                 
        with open(csvFilePath, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerows(data)
        summary = ""
        for idct, val in summaryDict.items(): 
            id, ct = divmod(idct, len(self.CallTypes))
            species = self.SpeciesNames.loc[id][self.SpeciesLanguage]
            callType = ""
            if ct > 0: callType = '-' + self.CallTypes[ct]
            if val[0] == 1: summary += f"{species}{callType} 1 call {val[1]:.0%}, "
            else: summary += f"{species}{callType} {val[0]} calls {val[2]:.0%}-{val[1]:.0%}, "
        return summary
        
    def Insert(self, speciesId, callTypeId, callTmin, callTmax, callFmin, callFmax):
        print(f"Insert {speciesId=} {callTypeId=} {callTmin=} {callTmax=} {callFmin=} {callFmax=}")
        callInserted = False
        arr = []
        if self.CallsNP is not None:
            for call in self.CallsNP:
                id=int(call[0]); t1=call[1]; t2=call[2]; f1=call[3]; f2=call[4]; p1=call[5]; p2=call[6]; ct=int(call[7])
                if not callInserted and callTmax < t1: 
                    arr.append([speciesId, callTmin, callTmax, callFmin, callFmax, 0.8, 0.8, callTypeId])
                    callInserted = True
                if t2 < callTmin or f1 > callFmax or t1 > callTmax or t2 < callTmin:
                    arr.append([id, t1, t2, f1, f2, p1, p2, ct]) # exclude overlapped calls
        if not callInserted: arr.append([speciesId, callTmin, callTmax, callFmin, callFmax, 0.8, 0.8, callTypeId])
        print(f"BatCalls.Insert before{len(self.CallsNP)=}")
        self.CallsNP = numpy.array(arr, dtype='f')
        print(f"BatCalls.Insert after{len(self.CallsNP)=}")
        
    def Delete(self, callTmin, callTmax, callFmin, callFmax):
        print(f"Delete {callTmin=} {callTmax=} {callFmin=} {callFmax=}")
        arr = []
        if self.CallsNP is not None:
            for call in self.CallsNP:
                id=int(call[0]); t1=call[1]; t2=call[2]; f1=call[3]; f2=call[4]; p1=call[5]; p2=call[6]; ct=int(call[7])
                if t2 < callTmin or f1 > callFmax or t1 > callTmax or t2 < callTmin:
                    arr.append([id, t1, t2, f1, f2, p1, p2, ct]) # exclude overlapped calls
        print(f"BatCalls.Delete before{len(self.CallsNP)=}")
        self.CallsNP = numpy.array(arr, dtype='f')
        print(f"BatCalls.Delete after{len(self.CallsNP)=}")
        
    def FindFirstConsecutive(self):
        minT = 0
        if self.CallsNP is not None: 
            n = 0
            while n +1 < len(self.CallsNP) and self.CallsNP[n+1, 0] != self.CallsNP[n, 0] and (self.CallsNP[n+1, 1] - self.CallsNP[n, 1]) > 0.3: 
                n += 1 #more calls and not same species and too far apart
            if self.CallsNP.shape[0] > 0: 
                firstConsecutiveCallx = self.CallsNP[n, 1]
                if firstConsecutiveCallx > 0.01: minT =  firstConsecutiveCallx - 0.01
            print(f"FindFirstConsecutive {minT=}")                    
        return minT

    def GetSpeciesList(self):
        speciesList = []
        if self.CallsNP.shape[0] > 0: 
            cols = self.CallsNP[:, [0, 7]]
            idList = numpy.unique(cols, axis=0)
            #idList = numpy.unique(self.CallsNP[:, 0])
            if self.SpeciesLanguage is not None:
                sl = self.SpeciesLanguage;
                if sl == "EnglishAbbrev": sl = "English" # otherwise not unique 
                for ids in idList:
                    id = int(ids[0]); ct = int(ids[1])
                    if self.CallTypes[ct] == "Echolocation": speciesList.append(self.SpeciesNames.loc[id][sl])
                    else: speciesList.append(self.SpeciesNames.loc[id][sl] + '-' + self.CallTypes[ct])
        return speciesList
        
    def FindSpeciesMaxProb(self, id, ct=0):
        print(f"FindSpeciesMaxProb {id=} {ct=}")
        condition = (self.CallsNP[:,0] == id) & (self.CallsNP[:,7] == ct)
        selected_rows = self.CallsNP[condition]
        c = numpy.argmax(selected_rows[:, 6]) #max probaliity
        minT = selected_rows[c, 1]
        print(f"FindFirstConsecutive {minT=}")                    
        return minT
