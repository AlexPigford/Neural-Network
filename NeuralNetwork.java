import java.util.*;
import java.awt.*;
import java.awt.image.*;
public class NeuralNetwork{
    Neuron[][] layer;
    double[][] outputs;
    double[][] deltas;
    public NeuralNetwork(int layers){
        layer = new Neuron[layers][];
        outputs = new double[layers][];
        deltas = new double[layers][];
    }

    public int getLN(){
        return layer.length;
    }

    public NeuralNetwork clone(){
        NeuralNetwork n = new NeuralNetwork(layer.length);

        for(int i = 0;i<layer.length;i++){
            Neuron[] l = new Neuron[layer[i].length];
            n.outputs[i] = new double[layer[i].length];
            n.deltas[i] = new double[layer[i].length];
            for(int j = 0;j<layer[i].length;j++){
                l[j] = layer[i][j].clone();
            }
            n.layer[i] = l;
        }
        return n;
    }

    public void mutate(double chance, double rate){
        for(int i = 0;i<layer.length;i++){
            for(int j = 0;j<layer[i].length;j++){
                if(Math.random()<chance){
                    layer[i][j].b+=(1-Math.random()*2)*rate;
                }
                for(int g = 0;g<layer[i][j].weights.length;g++){
                    if(Math.random()<chance){
                        layer[i][j].weights[g]+=(1-Math.random()*2)*rate;
                    }
                }
            }
        }
    }

    public void mutate(double rate){
        for(int i = 0;i<layer.length;i++){
            for(int j = 0;j<layer[i].length;j++){
                layer[i][j].b+=(1-Math.random()*2)*rate;
                for(int g = 0;g<layer[i][j].weights.length;g++){
                    layer[i][j].weights[g]+=(1-Math.random()*2)*rate;
                }
            }
        }
    }

    public void setAll(int inC){
        for(int i = 0;i<layer.length;i++){
            outputs[i] = new double[layer[i].length];
            deltas[i] = new double[layer[i].length];
            for(int j = 0;j<layer[i].length;j++){
                if(i==0){
                    layer[i][j] = new Neuron(inC,0);
                }
                else{
                    layer[i][j] = new Neuron(layer[i-1].length,0);
                }

            }
        }
    }

    public void setAll(int inC, int hidC, int endC){
        for(int i = 0;i<layer.length;i++){
            if(i!=layer.length-1){
                layer[i] = new Neuron[hidC];
                outputs[i] = new double[hidC];
                deltas[i] = new double[hidC];

            }
            else{
                layer[i] = new Neuron[endC];
                outputs[i] = new double[endC];
                deltas[i] = new double[endC];
            }
            double set = 0;
            if(i==0){
                set= Math.sqrt(6.0/(hidC+inC));
            }
            else if (i == layer.length-1){
                set = Math.sqrt(6.0/(endC+hidC));
            }
            else{
                set = Math.sqrt(6.0/(hidC*2));
            }
            for(int j = 0;j<layer[i].length;j++){
                if(i==0){
                    layer[i][j] = new Neuron(inC,0);

                }
                else{
                    layer[i][j] = new Neuron(layer[i-1].length,0);
                }
                layer[i][j].setWR(set);
            }
        }
    }

    public void setAll(int inC, int[] hidC, int endC){
        for(int i = 0;i<layer.length;i++){
            if(i!=layer.length-1){
                layer[i] = new Neuron[hidC[i]];
                outputs[i] = new double[hidC[i]];
                deltas[i] = new double[hidC[i]];
            }
            else{
                layer[i] = new Neuron[endC];
                outputs[i] = new double[endC];
                deltas[i] = new double[endC];
            }
            double set = 0;
            if(i==0){
                set= Math.sqrt(6.0/(hidC[0]+inC));
            }
            else if (i == layer.length-1){
                set = Math.sqrt(6.0/(endC+hidC[hidC.length-1]));
            }
            else{
                set = Math.sqrt(6.0/(hidC[i]+hidC[i-1]));
            }
            for(int j = 0;j<layer[i].length;j++){
                if(i==0){
                    layer[i][j] = new Neuron(inC,0);
                }
                else{
                    layer[i][j] = new Neuron(layer[i-1].length,0);
                }
                layer[i][j].setWR(set);
            }
        }
    }

    public NeuralNetwork(Neuron[][] layer){
        this.layer = layer;
        outputs = new double[layer.length][];
        deltas = new double[layer.length][];
        for(int i = 0;i<outputs.length;i++){
            outputs[i] = new double[layer[i].length];
            deltas[i] = new double[layer[i].length];
        }
    }

    public void setLayer(int i,Neuron[] layer){
        this.layer[i] = layer;
        outputs[i] = new double[layer.length];
        deltas[i] = new double[layer.length];
    }

    public void setLayer(int i,Neuron n){
        layer[i] = new Neuron[] {n};
        outputs[i] = new double[1];
        deltas[i] = new double[1];
    }

    public double[] calculate(double[] nums){
        double[] values = new double[layer[0].length];
        for(int i = 0;i<layer[0].length;i++){
            double t = layer[0][i].calculate(nums);
            outputs[0][i] = t;
            values[i] = t;
        }
        for(int i = 1;i<layer.length;i++){

            double[] temp = new double[layer[i].length];
            for(int j = 0;j<layer[i].length;j++){
                double t = layer[i][j].calculate(values);
                outputs[i][j] = t;
                temp[j] = t;
            }
            values = temp;
        }

        return values;
    }

    public double error(double[] inputs, double target){
        double[] ans = calculate(inputs);
        double error = target - ans[0];
        return error*error;
    }

    public double[] errors(double[][] inputs, double[] targets){
        double[] errors = new double[targets.length];
        for(int i = 0;i<errors.length;i++){
            errors[i] = error(inputs[i],targets[i]);
        }return errors;
    }

    public double[][] errors(double[][] inputs, double[][] targets){
        double[][] result = new double[targets.length][];

        for(int i = 0; i < targets.length; i++){
            double[] prediction = calculate(inputs[i]);
            result[i] = new double[prediction.length];

            for(int j = 0; j < prediction.length; j++){
                double difference = prediction[j] - targets[i][j];
                result[i][j] = difference * difference;
            }
        }

        return result;
    }

    public double changeW(int i, int j,int w,double[][] inputs, double[] targets){
        double e1 = avgError(inputs,targets);
        layer[i][j].changeW(w,.001);
        double e2 = avgError(inputs,targets);
        layer[i][j].changeW(w,-.001);
        return (e1-e2)/.001;
    }

    public double changeB(int i, int j,double[][] inputs, double[] targets){
        double e1 = avgError(inputs,targets);
        layer[i][j].changeB(.001);
        double e2 = avgError(inputs,targets);
        layer[i][j].changeB(-.001);
        return (e1-e2)/.001;
    }

    public double avg(double[] nums){
        double sum = 0;
        for(double d : nums){
            sum+=d;
        }
        return sum/nums.length;
    }

    public double loss(ArrayList<Photo>  p){
        double sum = 0;
        for(Photo p1 : p){
            sum+=loss(p1);
        }
        return sum/p.size();
    }

    public double loss(Photo[] p){
        double sum = 0;
        for(Photo p1 : p){
            sum+=loss(p1);
        }
        return sum/p.length;
    }

    public double loss(Photo p){
        return loss(p.input,p.ans);
    }

    public double loss(double[] inputs, double[] ans){
        double[] think = calculate(inputs);
        double sum = 0;
        for(int i = 0;i<ans.length;i++){
            sum+=Math.pow(ans[i] - think[i],2);
        }
        return sum/ans.length;
    }

    public double loss(double[][] inputs, double[][] ans){
        double sum = 0;
        for(int i = 0;i<inputs.length;i++){
            sum+=loss(inputs[i],ans[i]);
        }
        return sum/inputs.length;
    }

    public void train(Photo[] p, double rate){
        int[] order = new int[p.length];
        for(int i = 0;i<order.length;i++){
            order[i] = i;
        }
        shuffleArray(order);
        for(int i = 0;i<order.length;i++){
            train(p[order[i]],rate);
        }
    }

    public void train(ArrayList<Photo> p, double rate){
        int[] order = new int[p.size()];
        for(int i = 0;i<order.length;i++){
            order[i] = i;
        }
        shuffleArray(order);
        for(int i = 0;i<order.length;i++){
            train(p.get(order[i]),rate);
        }
    }

    public void train(Photo p, double rate){
        train(p.input,p.ans,rate);
    }
    
    public void trainHand(Photo p, double rate){
        trainHand(p.input,p.ans,rate);
    }
    
    public void trainHand(ArrayList<Photo> p, double rate){
        int[] order = new int[p.size()];
        for(int i = 0;i<order.length;i++){
            order[i] = i;
        }
        shuffleArray(order);
        for(int i = 0;i<order.length;i++){
            trainHand(p.get(order[i]),rate);
        }
    }
    
    public double avgError(double[][] inputs, double[][] targets){
        double sum = 0;
        int count = 0;

        double[][] allErrors = errors(inputs, targets);

        for(int i = 0; i < allErrors.length; i++){
            for(int j = 0; j < allErrors[i].length; j++){
                sum += allErrors[i][j];
                count++;
            }
        }

        return sum / count;
    }

    public double avgError(double[][] inputs, double[] targets){
        return avg(errors(inputs,targets));
    }

    public void trainW2(double[][] inputs, double[] targets, double rate){
        for(int i = 0;i<layer.length;i++){
            for(int j = 0;j<layer[i].length;j++){
                for(int g = 0;g < layer[i][j].getNW();g++){
                    layer[i][j].changeW(g,rate*changeW(i,j,g,inputs,targets));
                }
            }
        }
    }

    public void trainB2(double[][] inputs, double[] targets, double rate){
        for(int i = 0;i<layer.length;i++){
            for(int j = 0;j<layer[i].length;j++){

                layer[i][j].changeB(rate*changeB(i,j,inputs,targets));

            }
        }
    }

    public void train2(double[][] inputs,double[] targets,double Wrate, double Brate){
        trainW2(inputs,targets,Wrate);
        trainB2(inputs,targets,Brate);
    }

    public double calcD(double a, double t){
        return 2*(a-t)*a*(1-a);
    }

    public void setD(double[] nums, double[] ans){

        calculate(nums);

        for(int i = 0;i<deltas[deltas.length-1].length;i++){
            double a = outputs[outputs.length-1][i];
            deltas[deltas.length-1][i] = calcD(a,ans[i]);
        }
        for(int i = layer.length-2;i>=0;i--){
            for(int j = 0;j<layer[i].length;j++){
                double b = outputs[i][j];
                b*=(1-b);
                double sum = 0;
                for(int g = 0;g<layer[i+1].length;g++){
                    double w = layer[i+1][g].getW(j);
                    w*=deltas[i+1][g];
                    sum+=w;
                }
                b*=sum;
                deltas[i][j] = b;
            }
        }
    }

    public double BG(int i, int j){

        return deltas[i][j];

    }

    public double WG(int i,int j, int g, double[] nums){
        if(i == 0){
            return nums[g]*deltas[i][j];
        }
        return outputs[i-1][g] * deltas[i][j];
    }

    public void train(double[] nums, double[] ans, double train){
        setD(nums,ans);
        for(int i = 0;i<layer.length;i++){
            for(int j = 0;j<layer[i].length;j++){
                for(int g = 0;g<layer[i][j].getNW();g++){
                    layer[i][j].changeW(g,-WG(i,j,g,nums)*train);

                }
                layer[i][j].changeB(-BG(i,j)*train);
            }
        }
    }

    public void train(double[][] nums, double[][] ans, double train){
        int[] order = new int[ans.length];
        for(int i = 0;i<ans.length;i++){
            order[i] = i;
        }
        shuffleArray(order);
        for(int i = 0;i<nums.length;i++){
            train(nums[order[i]],ans[order[i]],train);
        }
    }

    public void trainHand(double[] nums, double[] ans, double rate){
        calculate(nums);
        int last = layer.length - 1;
        for(int i = 0; i < deltas[last].length; i++){
            double a = outputs[last][i];
            int slot = i / 5;
            if(i % 5 == 0 || ans[slot * 5] > .5){
                deltas[last][i] = calcD(a, ans[i]);
            }
            else{
                deltas[last][i] = 0;
            }
        }

        for(int i = last - 1; i >= 0; i--){
            for(int j = 0; j < layer[i].length; j++){
                double b = outputs[i][j];
                b *= (1 - b);
                double sum = 0;
                for(int g = 0; g < layer[i+1].length; g++){
                    sum += layer[i+1][g].getW(j) * deltas[i+1][g];
                }
                deltas[i][j] = b * sum;
            }
        }
        for(int i = 0; i < layer.length; i++){
            for(int j = 0; j < layer[i].length; j++){
                for(int g = 0; g < layer[i][j].getNW(); g++){
                    layer[i][j].changeW(g, -WG(i, j, g, nums) * rate);
                }
                layer[i][j].changeB(-BG(i, j) * rate);
            }
        }
    }

    public static void shuffleArray(int[] array) {
        Random rand = new Random();
        for (int i = array.length - 1; i > 0; i--) {
            int randomIndex = rand.nextInt(i + 1);
            int temp = array[i];
            array[i] = array[randomIndex];
            array[randomIndex] = temp;
        }
    }

    public static int maxI(double[] nums){
        int max = 0;
        for(int i = 1;i<nums.length;i++){
            if(nums[i]>nums[max]){
                max = i;
            }
        }
        return max;
    }

    public static double max(double[] nums){
        double max = nums[0];
        for(int i = 1;i<nums.length;i++){
            max = Math.max(max,nums[i]);
        }
        return max;
    }

    public static void softMax(double[] nums){
        double max = NeuralNetwork.max(nums);
        double sum = 0;
        for(int i = 0;i<nums.length;i++){
            nums[i] = Math.exp(nums[i]-max);
            sum+=nums[i];
        }
        for(int i = 0;i<nums.length;i++){
            nums[i]/=sum;
        }
    }

    public double[] calculateSoftMax(double[] input){
        double[] ans = calculate(input);
        softMax(ans);
        return ans;
    }

    public static double[] linearlize(double[][] nums){
        double[] ans = new double[nums.length*nums[0].length];
        for(int i = 0;i<nums.length;i++){
            for(int j = 0;j<nums[0].length;j++){
                ans[i*nums[0].length+j] = nums[i][j];
            }
        }
        return ans;
    }

    public static double[][] delinearlize(double[] nums, int r, int c){
        double[][] ans = new double[r][c];
        for(int i = 0;i<r;i++){
            for(int j = 0;j<c;j++){
                ans[i][j] = nums[i*c+j];
            }
        }
        return ans;
    }

    public static double[][][] convertFromColor(Color[][] image){
        double[][][] converted = new double[3][][];
        converted[0] = new double[image.length][image[0].length];
        for(int i = 0;i<image.length;i++){
            for(int j = 0;j<image[0].length;j++){
                converted[0][i][j] = image[i][j].getRed()/255.0;
            }
        }
        converted[1] = new double[image.length][image[0].length];
        for(int i = 0;i<image.length;i++){
            for(int j = 0;j<image[0].length;j++){
                converted[1][i][j] = image[i][j].getGreen()/255.0;
            }
        }
        converted[2] = new double[image.length][image[0].length];
        for(int i = 0;i<image.length;i++){
            for(int j = 0;j<image[0].length;j++){
                converted[2][i][j] = image[i][j].getBlue()/255.0;
            }
        }
        return converted;
    }

    public static double[][] convertToUseable(BufferedImage im){
        BufferedImage resized = new BufferedImage(ImageSize, ImageSize, im.getType() == 0 ? BufferedImage.TYPE_INT_ARGB : im.getType());
        Graphics2D g = resized.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_NEAREST_NEIGHBOR);
        g.drawImage(im, 0, 0, ImageSize, ImageSize, null);
        g.dispose();
        im = resized;
        int[] rawPixels = im.getRGB(0, 0, ImageSize, ImageSize, null, 0, ImageSize);
        Color[][] grid = new Color[ImageSize][ImageSize];
        for (int y = 0; y < ImageSize; y++) {
            for (int x = 0; x < ImageSize; x++) {
                grid[y][x] = new Color(rawPixels[y * ImageSize + x], true);
            }
        }
        return convertFrom3d(convertFromColor(grid));
    }

    public static double[][] convertFrom3d(double[][][] nums){
        double[][] ans = new double[nums.length*nums[0].length][nums[0][0].length];
        for(int i = 0;i<nums.length;i++){
            for(int j = 0;j<nums[0].length;j++){
                for(int g = 0;g<nums[0][0].length;g++){
                    ans[i*nums[0].length+j][g] = nums[i][j][g];
                }
            }
        }
        return ans;
    }

    public static Color[][] convertToImage(double[][] nums){
        Color[][] im = new Color[nums.length/3][nums[0].length];
        for(int i = 0;i<im.length;i++){
            for(int j = 0;j<im[0].length;j++){
                im[i][j] = new Color((int)Math.round(nums[i][j]*255),(int)Math.round(nums[i+im.length][j]*255),(int)Math.round(nums[i+im.length*2][j]*255));
            }
        }return im;
    }

    public static BufferedImage convertToBufferedImage(Color[][] colors){
        BufferedImage im = new BufferedImage(colors[0].length,colors.length,BufferedImage.TYPE_INT_ARGB);
        for(int i = 0;i<colors.length;i++){
            for(int j = 0;j<colors[0].length;j++){
                im.setRGB(j,i,colors[i][j].getRGB());
            }
        }
        return im;
    }

    public double[] calculate(double[][] nums){
        return calculate(linearlize(nums));
    }

    public double[] calculateSoftMax(double[][] nums){
        return calculateSoftMax(linearlize(nums));
    }
    public static int ImageSize = 32;
}